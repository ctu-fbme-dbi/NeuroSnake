import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "record_hcp_preprocessed_import.py"
SPEC = importlib.util.spec_from_file_location("hcp_import", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_cli_accepts_empty_optional_source_uri_but_rejects_empty_file(tmp_path):
    import subprocess
    import sys
    artifact = tmp_path / "artifact"
    artifact.write_bytes(b"synthetic")
    output = tmp_path / "receipt.json"
    argv = [sys.executable, str(SCRIPT), "--kind", "test_artifact",
            "--subject", "SYNTHETIC", "--output", str(output),
            "--source", "source_uri=", "--file", f"data={artifact}"]
    result = subprocess.run(argv, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(output.read_text())
    assert receipt["source"]["source_uri"] == ""
    assert receipt["files"]["data"]["size_bytes"] == 9
    result = subprocess.run(argv[:-1] + ["data="], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Expected NAME=VALUE" in result.stderr


def test_gradient_count_accepts_fsl_and_n_by_3(tmp_path):
    bvals = tmp_path / "bvals"
    bvecs = tmp_path / "bvecs"
    bvals.write_text("0 1000 2000 1000\n")
    bvecs.write_text("1 0 0 1\n0 1 0 0\n0 0 1 0\n")
    assert MODULE.validate_hcp_gradients(bvals, bvecs) == 4

    n_by_3 = tmp_path / "vectors.txt"
    n_by_3.write_text("1 0 0\n0 1 0\n0 0 1\n1 0 0\n")
    assert MODULE.gradient_count(n_by_3) == 4


def test_gradient_mismatch_is_rejected(tmp_path):
    bvals = tmp_path / "bvals"
    bvecs = tmp_path / "bvecs"
    bvals.write_text("0 1000\n")
    bvecs.write_text("1 0 0\n0 1 0\n0 0 1\n")
    try:
        MODULE.validate_hcp_gradients(bvals, bvecs)
    except ValueError as error:
        assert "mismatch" in str(error)
    else:
        raise AssertionError("mismatched gradient tables were accepted")


def test_provenance_records_hashes_and_source_manifest(tmp_path):
    files = {}
    for name, content in {
        "data": b"fake-nifti",
        "bvals": b"0 1000\n",
        "bvecs": b"1 0\n0 1\n0 0\n",
        "brain_mask": b"fake-mask",
        "t1": b"fake-t1",
    }.items():
        path = tmp_path / name
        path.write_bytes(content)
        files[name] = path
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"source": "HCP", "subject": "900001"}))
    output = tmp_path / "provenance.json"

    result = MODULE.record_import(
        kind="hcp_preprocessed_dwi",
        subject="900001",
        files=files,
        output=output,
        source_manifest=manifest,
        details={"neurosnake_preprocessing": "skipped"},
    )

    assert result["gradient_volume_count"] == 2
    assert result["source"]["source"] == "HCP"
    assert len(result["files"]["data"]["sha256"]) == 64
    assert json.loads(output.read_text())["subject"] == "900001"


def test_raw_provenance_counts_both_phases_and_records_policy(tmp_path):
    files = {}
    for name, content in {
        "first_data": b"first-nifti",
        "first_bvals": b"0 1000\n",
        "first_bvecs": b"1 0\n0 1\n0 0\n",
        "reverse_data": b"reverse-nifti",
        "reverse_bvals": b"0 1000 2000\n",
        "reverse_bvecs": b"1 0 0\n0 1 0\n0 0 1\n",
        "t1": b"same-structural-control",
    }.items():
        path = tmp_path / name
        path.write_bytes(content)
        files[name] = path

    output = tmp_path / "raw_input.json"
    result = MODULE.record_import(
        kind="raw_dwi",
        subject="900001",
        files=files,
        output=output,
        source_fields={"source": "HCP raw", "source_uri": "HCP_1200/900001/raw"},
        details={
            "coordinate_space": "HCP_native_DWI_acquisition",
            "gradient_geometry_correction": "not_applied_by_NeuroSnake",
            "gradient_deviation_modeling": (
                "not_applied_by_NeuroSnake_recomputed_models"
            ),
        },
    )

    assert result["gradient_volume_count"] == 5
    assert result["source"]["source"] == "HCP raw"
    assert result["details"]["gradient_geometry_correction"] == (
        "not_applied_by_NeuroSnake"
    )
    assert len(result["files"]["t1"]["sha256"]) == 64


def test_bedpostx_gradient_deviation_status_is_verified_from_commands(tmp_path):
    commands = tmp_path / "commands.txt"
    commands.write_text("xfibres_gpu --gradnonlin=grad_dev.nii.gz --data=data\n")
    required = tmp_path / "merged_th1samples.nii.gz"
    required.write_bytes(b"model")

    result = MODULE.record_import(
        kind="hcp_bedpostx",
        subject="900001",
        files={"commands": commands, "merged_th1samples": required},
        output=tmp_path / "bedpostx.json",
    )
    assert result["details"]["gradient_deviation_modeling"] == (
        "applied_verified_from_commands"
    )
    assert result["details"]["gradient_deviation_file_available"] == "false"

    commands.write_text("xfibres_gpu --data=data\n")
    result = MODULE.record_import(
        kind="hcp_bedpostx",
        subject="900001",
        files={"commands": commands, "merged_th1samples": required},
        output=tmp_path / "bedpostx-no-gradient.json",
    )
    assert result["details"]["gradient_deviation_modeling"] == (
        "not_applied_verified_from_commands"
    )
