import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_LIB = ROOT / "workflow/lib"
WORKFLOW_SCRIPTS = ROOT / "workflow/scripts"
for import_root in (WORKFLOW_LIB, WORKFLOW_SCRIPTS):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from build_target_parcellation import build_target_parcellation  # noqa: E402
from neurosnake.p3_maps import (  # noqa: E402
    P3_ANALYSIS_PARAMETERS,
    P3_FROZEN_TARGET_IDS,
    P3_POLICY,
    P3_TCKGEN_MECHANICS,
    P3_TCKGEN_PARAMETERS,
    _command_histories_from_text,
    _implementation_ledger,
    _validate_producer_contract,
    _validate_summary_for_seal,
    sha256_file,
    verify_current_p3_bundle_seal,
    verify_p3_seal_reference,
    verify_p3_selected_maps_against_seal,
    write_p3_bundle_seal,
)
from neurosnake.stochastic import mrtrix_rng_record  # noqa: E402


P3_IMPLEMENTATION = WORKFLOW_LIB
TCKGEN_RECEIPT = ROOT / "workflow/scripts/record_p3_tckgen_attestation.py"
POST_RECEIPT = ROOT / "workflow/scripts/record_p3_postanalysis_attestation.py"


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _record(role: str, path: Path) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
        "role": role,
    }


def _write_image(path: Path, value: float = 1.0) -> None:
    data = np.asarray([value, value + 1.0], dtype=np.float32).reshape((2, 1, 1))
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


def _run_receipt(arguments: list[str], *, check: bool = True):
    completed = subprocess.run(
        [sys.executable, *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and completed.returncode != 0:
        raise AssertionError(completed.stderr)
    return completed


def _target_manifest(target_ids: list[str]) -> dict[str, dict[str, str]]:
    return {
        target_id: {
            "unit_hit_over_attempts": f"{target_id}.unit_hit_over_attempts.nii.gz",
            "first_hit_arc_sum_over_attempts_mm": (
                f"{target_id}.first_hit_arc_sum_over_attempts_mm.nii.gz"
            ),
            "conditional_proportion": f"{target_id}.conditional_proportion.nii.gz",
            "nearest_core_unit_hit_over_attempts": (
                f"{target_id}.nearest_core_unit_hit_over_attempts.nii.gz"
            ),
            "nearest_core_arc_sum_over_attempts_mm": (
                f"{target_id}.nearest_core_arc_sum_over_attempts_mm.nii.gz"
            ),
        }
        for target_id in target_ids
    }


def _make_fixture(
    tmp_path: Path,
    *,
    union_count: int = 999,
    summary_track_count: int = 1000,
    target_ids: list[str] | None = None,
    weighting: str = "unit",
):
    shared = tmp_path / "shared"
    inputs = tmp_path / "inputs"
    bundle = shared / "p3_postanalysis"
    implementation = tmp_path / "implementation"
    for directory in (shared, inputs, bundle):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copytree(P3_IMPLEMENTATION / "p3prod", implementation / "p3prod")

    paths = {
        "fod": inputs / "wm_fod_norm.mif",
        "seed_mif": inputs / "seed.mif",
        "seed_mask_nifti": inputs / "seed.nii.gz",
        "union_target_mif": inputs / "union.mif",
        "midline_mif": inputs / "midline.mif",
        "midline_nifti": inputs / "midline.nii.gz",
        "tck": shared / "left_all.tck",
        "tck_stats": shared / "left_all_stats.txt",
        "output_seeds": shared / "left_all_seeds.csv",
        "producer_attestation": shared / "p3_tckgen_attestation.json",
        "postanalysis_attestation": shared / "p3_postanalysis_attestation.json",
    }
    for role in ("fod", "seed_mif", "union_target_mif", "midline_mif"):
        paths[role].write_bytes(f"{role}\n".encode())
    _write_image(paths["seed_mask_nifti"], 1.0)
    _write_image(paths["midline_nifti"], 0.0)
    paths["output_seeds"].write_text("0,0,0\n", encoding="utf-8")

    target_contract = "frozen-thalamus" if target_ids is None else "dynamic"
    tr_type = "st" if target_ids is None else "ct"
    target_ids = list(P3_FROZEN_TARGET_IDS) if target_ids is None else target_ids
    for index, target_id in enumerate(target_ids, start=1):
        target_path = inputs / f"{target_id}.nii.gz"
        _write_image(target_path, float(index))
        paths[f"target:{target_id}"] = target_path

    stage = (
        "tckgen_single_target_mrtrix_st_competitive_weighted"
        if tr_type == "st"
        else "tckgen_composite_mrtrix_ct_competitive_weighted"
    )
    stochastic = mrtrix_rng_record(
        {"stochastic_control": {"mode": "uncontrolled"}},
        stage,
        {"subject": "S1", "hemisphere": "left", "alg": "ants"},
        threads=P3_TCKGEN_PARAMETERS["threads"],
    )
    tckgen_argv = [
        "tckgen",
        str(paths["fod"].resolve()),
        str(paths["tck"].resolve()),
        "-algorithm",
        "iFOD2",
        "-seed_random_per_voxel",
        str(paths["seed_mif"].resolve()),
        "5000",
        "-output_seeds",
        str(paths["output_seeds"].resolve()),
        "-step",
        "0.5",
        "-angle",
        "45",
        "-minlength",
        "10",
        "-maxlength",
        "200",
        "-cutoff",
        "0.05",
        "-nthreads",
        "18",
        "-config",
        "TckgenEarlyExit",
        "0",
        "-seed_unidirectional",
        "-include",
        str(paths["union_target_mif"].resolve()),
        "-stop",
        "-exclude",
        str(paths["midline_mif"].resolve()),
        "-force",
    ]
    audit_paths = {
        "union_violations": shared / "native-union-violations.tck",
        "union_info": shared / "native-union-violations.tckinfo.txt",
        "midline_violations": shared / "native-midline-violations.tck",
        "midline_info": shared / "native-midline-violations.tckinfo.txt",
    }
    audit_argv = {
        "union_traversal": [
            "tckedit",
            str(paths["tck"].resolve()),
            str(audit_paths["union_violations"].resolve()),
            "-exclude",
            str(paths["union_target_mif"].resolve()),
            "-nthreads",
            "4",
            "-force",
        ],
        "midline_avoidance": [
            "tckedit",
            str(paths["tck"].resolve()),
            str(audit_paths["midline_violations"].resolve()),
            "-include",
            str(paths["midline_mif"].resolve()),
            "-nthreads",
            "4",
            "-force",
        ],
    }
    contract = {
        "profile": "p3_native_union_stop",
        "policy": P3_POLICY,
        "mode": "competitive",
        "mode_suffix": f"_competitive_weight-{weighting}",
        "command_cwd": str(tmp_path.resolve()),
        "artifact_identity": {
            "subject": "S1",
            "hemisphere": "left",
            "registration_backend": "ants",
        },
        "tractography_type": tr_type,
        "target_contract": target_contract,
        "target_ids": target_ids,
        "connectivity_weighting": weighting,
        "tckgen_parameters": dict(P3_TCKGEN_PARAMETERS),
        "tckgen_mechanics": dict(P3_TCKGEN_MECHANICS),
        "stochastic_control": stochastic,
        "native_audit_threads": 4,
        "expected_tckgen_argv": tckgen_argv,
        "expected_native_audit_argv": audit_argv,
    }

    command = shlex.join(tckgen_argv)
    paths["tck"].write_bytes(
        (f"mrtrix tracks\ncount: 1000\ncommand_history: {command}\nEND\n").encode()
    )
    paths["tck_stats"].write_text(
        f"Tracks file: left_all.tck\n  count: 1000\n  command_history: {command}\n",
        encoding="utf-8",
    )
    for name, key in (
        ("union_traversal", "union_violations"),
        ("midline_avoidance", "midline_violations"),
    ):
        audit_paths[key].write_bytes(
            (
                "mrtrix tracks\ncount: 0\n"
                f"command_history: {command}\n"
                f"command_history: {shlex.join(audit_argv[name])}\nEND\n"
            ).encode()
        )
    audit_paths["union_info"].write_text("  count: 0\n", encoding="utf-8")
    audit_paths["midline_info"].write_text("  count: 0\n", encoding="utf-8")

    tck_pre = shared / "p3_tckgen_pre_attestation.json"
    causal_arguments = [
        value
        for role in ("fod", "seed_mif", "union_target_mif", "midline_mif")
        for value in ("--causal-input", f"{role}={paths[role]}")
    ]
    receipt_identity = [
        "--command-cwd",
        str(tmp_path.resolve()),
        "--stochastic-record-json",
        json.dumps(stochastic, sort_keys=True, separators=(",", ":")),
    ]
    _run_receipt(
        [
            str(TCKGEN_RECEIPT),
            "--phase",
            "pre",
            "--output",
            str(tck_pre),
            *receipt_identity,
            *causal_arguments,
        ]
    )
    result_arguments = [
        value
        for role in ("tck", "output_seeds", "tck_stats")
        for value in ("--result-file", f"{role}={paths[role]}")
    ]
    _run_receipt(
        [
            str(TCKGEN_RECEIPT),
            "--phase",
            "final",
            "--output",
            str(paths["producer_attestation"]),
            "--pre-attestation",
            str(tck_pre),
            *receipt_identity,
            *causal_arguments,
            *result_arguments,
        ]
    )

    manifest = _target_manifest(target_ids)
    for index, target_maps in enumerate(manifest.values(), start=1):
        for relative in target_maps.values():
            _write_image(bundle / relative, float(index))
    for relative in (
        "accepted_counts.nii.gz",
        "accepted_over_attempts.nii.gz",
        "nohit_state.nii.gz",
        "wta_tie_state.nii.gz",
        "wta_labels.nii.gz",
    ):
        _write_image(bundle / relative, 1.0)
    (bundle / "seed_maps.npz").write_bytes(b"synthetic-npz\n")

    summary_roles = [
        "tck",
        "output_seeds",
        "seed_mask_nifti",
        "midline_nifti",
        *(f"target:{target_id}" for target_id in target_ids),
    ]
    input_ledger = [_record(role, paths[role]) for role in summary_roles]
    midline_count = 1
    core_count = min(union_count, 999)
    summary = {
        "schema_version": f"p3-production-analysis.result.v{2 if tr_type == 'st' else 3}",
        "target_contract": target_contract,
        "policy": P3_POLICY,
        "target_ids": target_ids,
        "starts_per_declared_seed_voxel": 5000,
        "parameters": dict(P3_ANALYSIS_PARAMETERS),
        "track_count": summary_track_count,
        "integrity": {
            "accepted_counts_within_attempt_contract": True,
            "accepted_seed_voxel_counts_conserve_track_count": True,
            "per_seed_primary_mass_within_accepted_counts": True,
            "fractional_primary_mass_conserved": True,
            "all_recorded_seeds_resolved_to_active_closed_mask_support": True,
            "accepted_count_total": summary_track_count,
            "fractional_primary_mass": float(core_count),
        },
        "p3_diagnostics": {
            "union_hit_count": union_count,
            "midline_any_count": midline_count,
            "core_valid_count": core_count,
            "midline_before_union_count": 1,
            "union_traversal_fraction": union_count / float(summary_track_count),
            "midline_avoidance_fraction": (
                summary_track_count - midline_count
            )
            / float(summary_track_count),
            "core_invariant_fraction": core_count / float(summary_track_count),
        },
        "output_manifest": {
            "npz": "seed_maps.npz",
            "target_maps": manifest,
            "state_maps": {
                "accepted_counts": "accepted_counts.nii.gz",
                "accepted_over_attempts": "accepted_over_attempts.nii.gz",
                "nohit": "nohit_state.nii.gz",
                "tie": "wta_tie_state.nii.gz",
                "wta": "wta_labels.nii.gz",
                "wta_nifti_labels": {
                    "-1": "tie",
                    "0": "no_hit",
                    **{
                        str(index): target_id
                        for index, target_id in enumerate(target_ids, start=1)
                    },
                },
            },
        },
        "input_paths": {
            "tck": str(paths["tck"].resolve()),
            "output_seeds": str(paths["output_seeds"].resolve()),
            "seed_mask": str(paths["seed_mask_nifti"].resolve()),
            "midline_mask": str(paths["midline_nifti"].resolve()),
            "targets": {
                target_id: str(paths[f"target:{target_id}"].resolve())
                for target_id in target_ids
            },
        },
        "input_file_ledger": input_ledger,
        "input_file_ledger_sha256": _canonical_sha256(input_ledger),
    }
    (bundle / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    selected_roles = [
        "tck",
        "output_seeds",
        "seed_mask_nifti",
        "midline_nifti",
        "union_target_mif",
        "midline_mif",
        "producer_attestation",
        *(f"target:{target_id}" for target_id in target_ids),
    ]
    selected_arguments = [
        value
        for role in selected_roles
        for value in ("--selected-input", f"{role}={paths[role]}")
    ]
    post_pre = shared / "p3_postanalysis_pre_attestation.json"
    _run_receipt(
        [
            str(POST_RECEIPT),
            "--phase",
            "pre",
            "--output",
            str(post_pre),
            "--implementation-root",
            str(implementation),
            *selected_arguments,
        ]
    )
    audit_arguments = [
        "--audit-file",
        f"union_violations_tck={audit_paths['union_violations']}",
        "--audit-file",
        f"union_info={audit_paths['union_info']}",
        "--audit-file",
        f"midline_violations_tck={audit_paths['midline_violations']}",
        "--audit-file",
        f"midline_info={audit_paths['midline_info']}",
    ]
    _run_receipt(
        [
            str(POST_RECEIPT),
            "--phase",
            "final",
            "--output",
            str(paths["postanalysis_attestation"]),
            "--pre-attestation",
            str(post_pre),
            "--implementation-root",
            str(implementation),
            "--bundle",
            str(bundle),
            *selected_arguments,
            *audit_arguments,
        ]
    )

    source_roles = [
        "fod",
        "seed_mif",
        "seed_mask_nifti",
        "union_target_mif",
        "midline_mif",
        "midline_nifti",
        "tck",
        "tck_stats",
        "output_seeds",
        "producer_attestation",
        "postanalysis_attestation",
        *(f"target:{target_id}" for target_id in target_ids),
    ]
    seal_path = shared / "p3_bundle_seal.json"
    return {
        "paths": paths,
        "audit_paths": audit_paths,
        "bundle": bundle,
        "implementation": implementation,
        "contract": contract,
        "source_roles": source_roles,
        "source_paths": [paths[role] for role in source_roles],
        "seal_path": seal_path,
        "summary": summary,
        "selected_maps": [
            bundle / manifest[target_id][
                "unit_hit_over_attempts" if weighting == "unit"
                else "first_hit_arc_sum_over_attempts_mm"
            ]
            for target_id in target_ids
        ],
    }


def _seal(fixture):
    write_p3_bundle_seal(
        bundle_dir=fixture["bundle"],
        output_path=fixture["seal_path"],
        source_roles=fixture["source_roles"],
        source_paths=fixture["source_paths"],
        producer_contract=fixture["contract"],
        implementation_root=fixture["implementation"],
        union_audit_tck=fixture["audit_paths"]["union_violations"],
        union_audit_info=fixture["audit_paths"]["union_info"],
        midline_audit_tck=fixture["audit_paths"]["midline_violations"],
        midline_audit_info=fixture["audit_paths"]["midline_info"],
    )
    return json.loads(fixture["seal_path"].read_text(encoding="utf-8"))


def _verify_current(fixture):
    return verify_current_p3_bundle_seal(
        seal_path=fixture["seal_path"],
        bundle_dir=fixture["bundle"],
        source_roles=fixture["source_roles"],
        source_paths=fixture["source_paths"],
        expected_producer_contract=fixture["contract"],
        implementation_root=fixture["implementation"],
        union_audit_tck=fixture["audit_paths"]["union_violations"],
        union_audit_info=fixture["audit_paths"]["union_info"],
        midline_audit_tck=fixture["audit_paths"]["midline_violations"],
        midline_audit_info=fixture["audit_paths"]["midline_info"],
    )


@pytest.mark.parametrize("weighting", ["unit", "path_length"])
def test_single_dynamic_seal_receipts_and_target_identity(tmp_path, weighting):
    fixture = _make_fixture(tmp_path, target_ids=["whole_striatum"], weighting=weighting)
    seal = _seal(fixture)
    assert _verify_current(fixture)["status"] == "sealed-current"
    verify_p3_selected_maps_against_seal(
        fixture["bundle"], fixture["selected_maps"], seal
    )
    verify_p3_seal_reference(
        fixture["seal_path"].parent, fixture["seal_path"].name,
        sha256_file(fixture["seal_path"]), expected_weighting=weighting,
        expected_tractography_type="ct", expected_target_ids=["whole_striatum"],
        expected_artifact_identity=fixture["contract"]["artifact_identity"],
    )
    bad = dict(fixture["contract"], target_ids=[])
    with pytest.raises(ValueError, match="safe, unique ordered targets"):
        _validate_producer_contract(bad)
    bad = dict(fixture["contract"], tractography_type="st", target_contract="frozen-thalamus")
    with pytest.raises(ValueError, match="frozen thalamus target order"):
        _validate_producer_contract(bad)
    fixture["selected_maps"][0].write_bytes(b"tampered")
    with pytest.raises(ValueError, match="bundle files are stale"):
        _verify_current(fixture)


def test_current_seal_round_trip_and_selected_map_tamper(tmp_path):
    fixture = _make_fixture(tmp_path)
    seal = _seal(fixture)
    assert _verify_current(fixture)["status"] == "sealed-current"
    verify_p3_selected_maps_against_seal(
        fixture["bundle"], fixture["selected_maps"], seal
    )

    fixture["selected_maps"][0].write_bytes(b"replaced\n")
    with pytest.raises(ValueError, match="selected map differs"):
        verify_p3_selected_maps_against_seal(
            fixture["bundle"], fixture["selected_maps"], seal
        )
    with pytest.raises(ValueError, match="bundle files are stale"):
        _verify_current(fixture)


def test_weighted_st_target_artifact_copies_seal_and_writes_exact_receipt(tmp_path):
    fixture = _make_fixture(tmp_path / "source")
    seal = _seal(fixture)
    rows = [
        {
            "compartment": "thalamus",
            "source_target_id": f"mask_{target_id}_L",
            "comparison_target_id": f"mask_{target_id}",
            "source_mask_path": str(fixture["paths"][f"target:{target_id}"]),
        }
        for target_id in P3_FROZEN_TARGET_IDS
    ]
    artifact = tmp_path / "target_artifact"
    build_target_parcellation(
        raw_map_paths=fixture["selected_maps"],
        target_rows=rows,
        seed_mask_path=fixture["paths"]["seed_mask_nifti"],
        out_dir=artifact,
        subject="S1",
        hemisphere="left",
        engine="mrtrix",
        registration_backend="ants",
        mode="competitive",
        connectivity_weighting="unit",
        raw_unit="mrtrix_first_union_unit_hit_per_attempt",
        p3_bundle_dir=fixture["bundle"],
        p3_seal_source=fixture["seal_path"],
        p3_seal=seal,
    )

    provenance = json.loads(
        (artifact / "target_parcellation_provenance.json").read_text()
    )
    receipt = json.loads((artifact / ".complete").read_text())
    assert receipt["artifact_identity"] == provenance["artifact_identity"]
    assert receipt["provenance_sha256"] == sha256_file(
        artifact / "target_parcellation_provenance.json"
    )
    assert receipt["result_ledger_sha256"] == provenance["result_files"][
        "ledger_sha256"
    ]
    assert provenance["source_inputs_pre"] == provenance["source_inputs_post"]
    assert provenance["p3_seal"] == {
        "path": "p3_bundle_seal.json",
        "sha256": sha256_file(fixture["seal_path"]),
    }
    assert "target_parcellation_provenance.json" not in {
        row["path"] for row in provenance["result_files"]["files"]
    }
    assert ".complete" not in {
        row["path"] for row in provenance["result_files"]["files"]
    }
    verify_p3_seal_reference(
        artifact,
        "p3_bundle_seal.json",
        provenance["p3_seal"]["sha256"],
        expected_weighting="unit",
        expected_tractography_type="st",
        expected_target_ids=P3_FROZEN_TARGET_IDS,
        expected_artifact_identity={
            "subject": "S1",
            "hemisphere": "left",
            "registration_backend": "ants",
        },
    )


def test_seal_binds_weighting_identity_code_and_counts(tmp_path):
    fixture = _make_fixture(tmp_path)
    _seal(fixture)

    wrong_contract = json.loads(json.dumps(fixture["contract"]))
    wrong_contract["artifact_identity"]["subject"] = "S2"
    with pytest.raises(ValueError, match="producer contract"):
        verify_current_p3_bundle_seal(
            seal_path=fixture["seal_path"],
            bundle_dir=fixture["bundle"],
            source_roles=fixture["source_roles"],
            source_paths=fixture["source_paths"],
            expected_producer_contract=wrong_contract,
            implementation_root=fixture["implementation"],
            union_audit_tck=fixture["audit_paths"]["union_violations"],
            union_audit_info=fixture["audit_paths"]["union_info"],
            midline_audit_tck=fixture["audit_paths"]["midline_violations"],
            midline_audit_info=fixture["audit_paths"]["midline_info"],
        )

    (fixture["implementation"] / "p3prod/analysis.py").write_text(
        "# changed\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="implementation"):
        _verify_current(fixture)


def test_independent_nifti_boundary_gate_accepts_001_and_rejects_above(tmp_path):
    accepted = _make_fixture(tmp_path / "accepted", union_count=999)
    _seal(accepted)

    rejected = _make_fixture(tmp_path / "rejected", union_count=998)
    source_records = [
        _record(role, path)
        for role, path in zip(rejected["source_roles"], rejected["source_paths"])
    ]
    with pytest.raises(ValueError, match="exceeds the frozen 0.001 gate"):
        _validate_summary_for_seal(
            rejected["summary"],
            contract=rejected["contract"],
            source_records=source_records,
        )


def test_receipts_detect_input_and_implementation_drift(tmp_path):
    fixture = _make_fixture(tmp_path / "fixture")
    causal = tmp_path / "causal"
    causal.mkdir()
    causal_paths = []
    for role in ("fod", "seed_mif", "union_target_mif", "midline_mif"):
        path = causal / role
        path.write_text(role, encoding="utf-8")
        causal_paths.append((role, path))
    pre = tmp_path / "pre.json"
    identity = [
        "--command-cwd",
        str(tmp_path.resolve()),
        "--stochastic-record-json",
        json.dumps(fixture["contract"]["stochastic_control"]),
    ]
    causal_args = [
        value
        for role, path in causal_paths
        for value in ("--causal-input", f"{role}={path}")
    ]
    _run_receipt(
        [
            str(TCKGEN_RECEIPT),
            "--phase",
            "pre",
            "--output",
            str(pre),
            *identity,
            *causal_args,
        ]
    )
    causal_paths[0][1].write_text("changed", encoding="utf-8")
    changed_args = [
        value
        for role, path in causal_paths
        for value in ("--causal-input", f"{role}={path}")
    ]
    completed = _run_receipt(
        [
            str(TCKGEN_RECEIPT),
            "--phase",
            "final",
            "--output",
            str(tmp_path / "final.json"),
            "--pre-attestation",
            str(pre),
            *identity,
            *changed_args,
            "--result-file",
            f"tck={fixture['paths']['tck']}",
            "--result-file",
            f"output_seeds={fixture['paths']['output_seeds']}",
            "--result-file",
            f"tck_stats={fixture['paths']['tck_stats']}",
        ],
        check=False,
    )
    assert completed.returncode != 0
    assert "causal inputs changed" in completed.stderr

    incomplete_implementation = tmp_path / "incomplete"
    shutil.copytree(fixture["implementation"], incomplete_implementation)
    (incomplete_implementation / "p3prod/streaming.py").unlink()
    with pytest.raises(ValueError, match="inventory"):
        _implementation_ledger(incomplete_implementation)

    selected_path = fixture["paths"]["tck"]
    post_pre = tmp_path / "post_pre.json"
    _run_receipt(
        [
            str(POST_RECEIPT),
            "--phase",
            "pre",
            "--output",
            str(post_pre),
            "--implementation-root",
            str(fixture["implementation"]),
            "--selected-input",
            f"tck={selected_path}",
        ]
    )
    (fixture["implementation"] / "p3prod/analysis.py").write_text(
        "# implementation drift\n", encoding="utf-8"
    )
    completed = _run_receipt(
        [
            str(POST_RECEIPT),
            "--phase",
            "final",
            "--output",
            str(tmp_path / "post_final.json"),
            "--pre-attestation",
            str(post_pre),
            "--implementation-root",
            str(fixture["implementation"]),
            "--selected-input",
            f"tck={selected_path}",
            "--bundle",
            str(fixture["bundle"]),
        ],
        check=False,
    )
    assert completed.returncode != 0
    assert "implementation changed" in completed.stderr


def test_producer_contract_rejects_rng_target_order_and_weighting_drift(tmp_path):
    fixture = _make_fixture(tmp_path)
    contract = fixture["contract"]
    _validate_producer_contract(contract)

    wrong_rng = json.loads(json.dumps(contract))
    wrong_rng["stochastic_control"]["stage_seed"] = 42
    with pytest.raises(ValueError, match="stochastic-control derivation"):
        _validate_producer_contract(wrong_rng)

    wrong_order = json.loads(json.dumps(contract))
    wrong_order["target_ids"] = list(reversed(wrong_order["target_ids"]))
    with pytest.raises(ValueError, match="frozen thalamus target order"):
        _validate_producer_contract(wrong_order)

    wrong_weighting = json.loads(json.dumps(contract))
    wrong_weighting["connectivity_weighting"] = "path_length"
    with pytest.raises(ValueError, match="mode suffix identities differ"):
        _validate_producer_contract(wrong_weighting)

    reordered_roles = list(fixture["source_roles"])
    reordered_roles[0], reordered_roles[1] = reordered_roles[1], reordered_roles[0]
    with pytest.raises(ValueError, match="reordered"):
        write_p3_bundle_seal(
            bundle_dir=fixture["bundle"],
            output_path=fixture["seal_path"],
            source_roles=reordered_roles,
            source_paths=fixture["source_paths"],
            producer_contract=contract,
            implementation_root=fixture["implementation"],
            union_audit_tck=fixture["audit_paths"]["union_violations"],
            union_audit_info=fixture["audit_paths"]["union_info"],
            midline_audit_tck=fixture["audit_paths"]["midline_violations"],
            midline_audit_info=fixture["audit_paths"]["midline_info"],
        )


def test_history_parser_accepts_repeated_and_indented_real_formats():
    first = ["tckgen", "fod.mif", "tracks.tck", "-force"]
    second = ["tckedit", "tracks.tck", "audit.tck", "-force"]
    raw = "\n".join(
        (
            f"command_history: {shlex.join(first)} (version=3.0.4)",
            f"command_history: {shlex.join(second)} (version=3.0.4)",
        )
    )
    pretty = "\n".join(
        (
            f"  command_history: {shlex.join(first)} (version=3.0.4)",
            f"                   {shlex.join(second)} (version=3.0.4)",
            "  count: 0",
        )
    )
    assert _command_histories_from_text(raw, context="raw") == [first, second]
    assert _command_histories_from_text(pretty, context="pretty") == [first, second]
