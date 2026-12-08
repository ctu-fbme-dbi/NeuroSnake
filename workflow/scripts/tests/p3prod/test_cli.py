import json

from p3prod.cli import main
from p3prod.constants import TARGET_IDS


def test_cli_runs_one_complete_analysis(synthetic_inputs, capsys):
    output = synthetic_inputs["tmp_path"] / "cli-output"
    arguments = [
        "--tck",
        synthetic_inputs["tck"],
        "--seeds",
        synthetic_inputs["seeds"],
        "--seed-mask",
        synthetic_inputs["seed_mask"],
        "--midline-mask",
        synthetic_inputs["midline_mask"],
    ]
    for target in TARGET_IDS:
        arguments.extend(
            ["--target", f"{target}={synthetic_inputs['targets'][target]}"]
        )
    arguments.extend(
        [
            "--length-histogram-edges-mm",
            "0,1,3,5",
            "--output-dir",
            str(output),
        ]
    )
    assert main(arguments) == 0
    response = json.loads(capsys.readouterr().out)
    assert response["track_count"] == 3
    assert response["declared_seed_voxel_count"] == 4
    assert (output / "summary.json").is_file()


def test_cli_dynamic_contract_writes_declared_composite_channels(
    synthetic_inputs, capsys
):
    output = synthetic_inputs["tmp_path"] / "cli-dynamic-output"
    arguments = [
        "--tck", synthetic_inputs["tck"],
        "--seeds", synthetic_inputs["seeds"],
        "--seed-mask", synthetic_inputs["seed_mask"],
        "--midline-mask", synthetic_inputs["midline_mask"],
        "--target-contract", "dynamic",
        "--target", f"striosome={synthetic_inputs['targets']['motor']}",
        "--target", f"matrix={synthetic_inputs['targets']['occipital']}",
        "--length-histogram-edges-mm", "0,1,3,5",
        "--output-dir", str(output),
    ]

    assert main(arguments) == 0
    capsys.readouterr()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["schema_version"] == "p3-production-analysis.result.v3"
    assert summary["target_ids"] == ["striosome", "matrix"]
    assert (output / "striosome.first_hit_arc_sum_over_attempts_mm.nii.gz").is_file()


def test_cli_seed_mask_boundary_default_is_the_production_constant():
    from p3prod.cli import parser
    from p3prod.constants import DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM

    arguments = parser().parse_args(
        [
            "--tck", "t.tck", "--seeds", "s.csv", "--seed-mask", "m.nii.gz",
            "--midline-mask", "x.nii.gz", "--output-dir", "out",
            "--length-histogram-edges-mm", "0,1", "--target", "motor=a.nii.gz",
        ]
    )

    assert arguments.seed_mask_boundary_tolerance_mm == (
        DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM
    )
    assert DEFAULT_SEED_MASK_BOUNDARY_TOLERANCE_MM == 1.0e-4
