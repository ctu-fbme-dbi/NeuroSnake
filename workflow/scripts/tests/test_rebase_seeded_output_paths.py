import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "workflow/scripts/rebase_seeded_output_paths.py"
SPEC = importlib.util.spec_from_file_location("rebase_seeded_output_paths", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _snapshot_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_rebases_only_known_operational_manifests(tmp_path):
    subject_root = tmp_path / "new_job/Data/output/900001"
    old_root = "/scratch/user/old_job/Data/output/900001"
    new_root = str(subject_root)

    target_list = _write(
        subject_root / "fsl_tract/targets/right_ants_st_competitive_targets.txt",
        f"{old_root}/masks_dwi/target_right/motor.nii.gz\n",
    )
    target_map = _write(
        subject_root / "fsl_tract/targets/right_ants_st_competitive_target_map.tsv",
        "seed_basename\tcompartment\ttarget_path\n"
        f"seeds_to_motor.nii.gz\tthalamus\t{old_root}/masks_dwi/target_right/motor.nii.gz\n",
    )
    output_seeds = _write(
        subject_root / "fsl_tract/tractography_st_right/output_seeds.txt",
        f"{old_root}/fsl_tract/tractography_st_right/seeds_to_motor.nii.gz\n",
    )
    target_provenance = _write(
        subject_root
        / "target_parcellation/fsl/right_ants_competitive/target_parcellation_provenance.json",
        json.dumps(
            {
                "manifest_schema_version": "neurosnake-target-manifest-v2",
                "seed_mask_path": f"{old_root}/masks_dwi/seed.nii.gz",
            }
        ),
    )
    legacy_complete = _write(
        subject_root / "target_parcellation/fsl/right_ants_competitive/.complete",
        "ok\n",
    )
    unrelated = _write(
        subject_root / "masks/unrelated_provenance.json",
        json.dumps({"historical_path": f"{old_root}/masks/original.nii.gz"}),
    )

    files, replacements, roots = MODULE.rebase_subject_manifests(subject_root)

    assert files == 4
    assert replacements == 4
    assert roots == {old_root}
    for path in (target_list, target_map, output_seeds, target_provenance):
        text = path.read_text(encoding="utf-8")
        assert old_root not in text
        assert new_root in text
    assert old_root in unrelated.read_text(encoding="utf-8")
    assert legacy_complete.read_text(encoding="utf-8") == "ok\n"

    assert MODULE.rebase_subject_manifests(subject_root) == (0, 0, set())


def test_rebases_multiple_prior_output_roots(tmp_path):
    subject_root = tmp_path / "current/Data/output/sub-01"
    first = "/scratch/first/Data/output/sub-01"
    second = "/storage/previous/output/sub-01"
    manifest = _write(
        subject_root / "mrtrix_tract_st/left/results/st_target_compartment_map.tsv",
        f"first\t{first}/a.mif\nsecond\t{second}/b.mif\n",
    )

    files, replacements, roots = MODULE.rebase_subject_manifests(subject_root)

    assert (files, replacements, roots) == (1, 2, {first, second})
    assert manifest.read_text(encoding="utf-8") == (
        f"first\t{subject_root}/a.mif\nsecond\t{subject_root}/b.mif\n"
    )


@pytest.mark.parametrize(
    ("relative_path", "payload"),
    [
        (
            "fsl_tract/tractography_st_left_results/fsl_probtrackx_receipt.json",
            {"schema_version": "neurosnake.fsl-probtrackx-receipt.v1"},
        ),
        (
            "fsl_tract/tractography_st_left_results/left_thalamus_raw_derivation.json",
            {"schema_version": "neurosnake.fsl-raw-compartment-receipt.v1"},
        ),
        (
            "fsl_tract/tractography_st_left_results/fsl_compartment_bundle.json",
            {"schema_version": "neurosnake.fsl-compartment-bundle.v2"},
        ),
        (
            "mrtrix_tract_st/left_ants/p3_tckgen_pre_attestation.json",
            {"schema_version": "neurosnake.p3-tckgen-pre-attestation.v1"},
        ),
        (
            "mrtrix_tract_st/left_ants/p3_tckgen_attestation.json",
            {"schema_version": "neurosnake.p3-tckgen-attestation.v1"},
        ),
        (
            "mrtrix_tract_st/left_ants/p3_postanalysis_pre_attestation.json",
            {"schema_version": "neurosnake.p3-postanalysis-pre-attestation.v1"},
        ),
        (
            "mrtrix_tract_st/left_ants/p3_postanalysis_attestation.json",
            {"schema_version": "neurosnake.p3-postanalysis-attestation.v1"},
        ),
        (
            "mrtrix_tract_st/left_ants/p3_bundle_seal.json",
            {"schema_version": "neurosnake.p3-bundle-seal.v1"},
        ),
        (
            "target_parcellation/mrtrix/left_ants_competitive/.complete",
            {
                "schema_version": "neurosnake-target-parcellation-receipt.v1",
                "status": "complete",
                "artifact_identity": {"connectivity_weighting": "unit"},
            },
        ),
    ],
    ids=(
        "fsl-producer",
        "fsl-raw",
        "fsl-bundle",
        "p3-producer-pre",
        "p3-producer",
        "p3-postanalysis-pre",
        "p3-postanalysis",
        "p3-bundle",
        "target-v3",
    ),
)
def test_sealed_weighted_evidence_refuses_before_any_rebase_write(
    tmp_path, relative_path, payload
):
    subject_root = tmp_path / "new_job/Data/output/900001"
    old_root = "/scratch/user/old_job/Data/output/900001"
    operational = _write(
        subject_root / "fsl_tract/targets/left_ants_st_competitive_targets.txt",
        f"{old_root}/masks_dwi/target_left/motor.nii.gz\n",
    )
    _write(subject_root / relative_path, json.dumps(payload, sort_keys=True) + "\n")
    before = _snapshot_bytes(subject_root)

    with pytest.raises(MODULE.SealedWeightedEvidenceError) as caught:
        MODULE.rebase_subject_manifests(subject_root)

    assert "current sealed weighted evidence is path/history bound" in str(
        caught.value
    )
    assert "must not be rebased" in str(caught.value)
    assert _snapshot_bytes(subject_root) == before
    assert old_root in operational.read_text(encoding="utf-8")


def test_cli_reports_stable_refusal_without_traceback(tmp_path):
    subject_root = tmp_path / "new_job/Data/output/sub-01"
    _write(
        subject_root / "renamed-current-evidence.json",
        json.dumps({"schema_version": "neurosnake.p3-bundle-seal.v1"}),
    )

    result = subprocess.run(
        [sys.executable, SCRIPT, "--subject-root", subject_root],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.startswith("NEUROSNAKE_SEEDED_PATH_REBASE_REFUSED: ")
    assert "current sealed weighted evidence is path/history bound" in result.stderr
    assert "renamed-current-evidence.json" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("relative_path", "contents"),
    [
        (
            "fsl_tract/results/fsl_probtrackx_receipt.json",
            "{not-json\n",
        ),
        (
            "fsl_tract/results/fsl_probtrackx_receipt_thalamus.json",
            "[]\n",
        ),
        (
            "fsl_tract/results/left_thalamus_raw_derivation.json",
            "{}\n",
        ),
        (
            "fsl_tract/results/fsl_compartment_bundle.json",
            "{not-json\n",
        ),
        (
            "mrtrix_tract_st/left/p3_tckgen_pre_attestation.json",
            "{not-json\n",
        ),
        (
            "mrtrix_tract_st/left/p3_tckgen_attestation.json",
            "{}\n",
        ),
        (
            "mrtrix_tract_st/left/p3_postanalysis_pre_attestation.json",
            "[]\n",
        ),
        (
            "mrtrix_tract_st/left/p3_postanalysis_attestation.json",
            "{not-json\n",
        ),
        (
            "mrtrix_tract_st/left/p3_bundle_seal.json",
            "{}\n",
        ),
        (
            "target_parcellation/fsl/left_ants_competitive_weight-unit/.complete",
            "ok\n",
        ),
        (
            "target_parcellation/mrtrix/left_ants_competitive_weight-path_length/.complete",
            "{not-json\n",
        ),
    ],
    ids=(
        "fsl-producer",
        "fsl-compartment-producer",
        "fsl-raw",
        "fsl-bundle",
        "p3-producer-pre",
        "p3-producer",
        "p3-postanalysis-pre",
        "p3-postanalysis",
        "p3-bundle",
        "target-unit",
        "target-path-length",
    ),
)
def test_malformed_known_evidence_filename_refuses_without_byte_changes(
    tmp_path, relative_path, contents
):
    subject_root = tmp_path / "new_job/Data/output/900001"
    old_root = "/scratch/user/old_job/Data/output/900001"
    operational = _write(
        subject_root / "fsl_tract/targets/left_ants_st_competitive_targets.txt",
        f"{old_root}/masks_dwi/target_left/motor.nii.gz\n",
    )
    _write(subject_root / relative_path, contents)
    before = _snapshot_bytes(subject_root)

    with pytest.raises(MODULE.SealedWeightedEvidenceError) as caught:
        MODULE.rebase_subject_manifests(subject_root)

    assert "must not be rebased" in str(caught.value)
    assert _snapshot_bytes(subject_root) == before
    assert old_root in operational.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "relative_path",
    [
        "fsl_tract/results/fsl_compartment_bundle.json",
        "mrtrix_tract_st/left/p3_bundle_seal.json",
        "target_parcellation/fsl/left_ants_competitive_weight-unit/.complete",
    ],
    ids=("fsl", "p3", "target-v3"),
)
def test_unreadable_known_evidence_filename_refuses_without_byte_changes(
    tmp_path, monkeypatch, relative_path
):
    subject_root = tmp_path / "new_job/Data/output/900001"
    old_root = "/scratch/user/old_job/Data/output/900001"
    operational = _write(
        subject_root / "fsl_tract/targets/left_ants_st_competitive_targets.txt",
        f"{old_root}/masks_dwi/target_left/motor.nii.gz\n",
    )
    evidence = _write(subject_root / relative_path, "{}\n")
    before = _snapshot_bytes(subject_root)
    original_read_text = Path.read_text

    def unreadable(path, *args, **kwargs):
        if path == evidence:
            raise PermissionError("simulated unreadable evidence")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", unreadable)

    with pytest.raises(MODULE.SealedWeightedEvidenceError) as caught:
        MODULE.rebase_subject_manifests(subject_root)

    assert "unreadable or malformed" in str(caught.value)
    assert _snapshot_bytes(subject_root) == before
    assert old_root in operational.read_text(encoding="utf-8")
