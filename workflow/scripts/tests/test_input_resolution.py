"""Provider-neutral input resolution and integrity contracts."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
LIB = ROOT / "workflow/lib"
sys.path.insert(0, str(LIB))

from neurosnake.errors import PreflightError  # noqa: E402
from neurosnake.inputs import resolve_exactly_one, resolve_input_cohort  # noqa: E402


def _image(path: Path, shape: tuple[int, ...], *, ones: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ones(shape, dtype=np.float32) if ones else np.zeros(shape, dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


def _raw_subject(root: Path, subject: str, *, shells=(0, 1000)) -> None:
    base = root / subject / "base"
    for phase in ("AP", "PA"):
        _image(base / f"{phase}.nii.gz", (2, 2, 2, len(shells)))
        (base / f"{phase}.bval").write_text(" ".join(map(str, shells)) + "\n")
        rows = [" ".join("0" for _ in shells) for _ in range(3)]
        (base / f"{phase}.bvec").write_text("\n".join(rows) + "\n")
        (base / f"{phase}.json").write_text('{"TotalReadoutTime": 0.05}\n')
    _image(base / "T1.nii.gz", (2, 2, 2))


def _config(root: Path, subjects: list[str] | None = None) -> dict:
    return {
        "input_path": str(root),
        "input_layout": {
            "mode": "custom",
            "custom": {"subject_dir": "{subject}/base"},
            "bids": {},
        },
        "input_data": {"processing_level": "raw"},
        "dwi_preprocessing": {"phase_pair": ["AP", "PA"]},
        "pipeline_settings": {"subjects": subjects},
    }


def test_custom_provider_is_default_and_does_not_require_bids(tmp_path: Path):
    _raw_subject(tmp_path, "clinical-01")
    manifest = resolve_input_cohort(_config(tmp_path, ["clinical-01"]))
    assert manifest.provider == "custom"
    assert manifest.subjects == ("clinical-01",)
    assert manifest.path("clinical-01", "ap.nifti").endswith("AP.nii.gz")
    assert manifest.multishell is False


def test_discovered_custom_cohort_fails_as_one_aggregated_incomplete_set(tmp_path: Path):
    _raw_subject(tmp_path, "complete")
    (tmp_path / "incomplete" / "base").mkdir(parents=True)
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort(_config(tmp_path))
    assert caught.value.record.code == "INPUT_SUBJECT_INCOMPLETE"
    assert [issue["subject"] for issue in caught.value.details] == ["incomplete"]


def test_exactly_one_never_uses_sorted_order_to_choose(tmp_path: Path):
    (tmp_path / "a.nii.gz").touch()
    (tmp_path / "b.nii.gz").touch()
    with pytest.raises(PreflightError) as caught:
        resolve_exactly_one(tmp_path, "*.nii.gz", role="seed")
    assert caught.value.record.code == "INPUT_MATCH_AMBIGUOUS"
    assert caught.value.details["matches"] == [
        str(tmp_path / "a.nii.gz"),
        str(tmp_path / "b.nii.gz"),
    ]


def test_hcp_preprocessed_provider_preserves_non_bids_contract(tmp_path: Path):
    base = tmp_path / "900001" / "base"
    hcp = base / "hcp_preprocessed"
    _image(hcp / "data.nii.gz", (2, 2, 2, 2))
    (hcp / "bvals").write_text("0 1000\n")
    (hcp / "bvecs").write_text("0 0\n0 0\n0 0\n")
    _image(hcp / "nodif_brain_mask.nii.gz", (2, 2, 2), ones=True)
    (hcp / "import_manifest.json").write_text('{"source": "HCP"}\n')
    _image(base / "T1.nii.gz", (2, 2, 2))
    config = _config(tmp_path, ["900001"])
    config["input_data"] = {
        "processing_level": "hcp_preprocessed",
        "hcp_preprocessed": {},
    }
    config["dwi_preprocessing"]["hcp_pipeline"] = "HCP_1200"
    manifest = resolve_input_cohort(config)
    assert manifest.provider == "hcp_preprocessed"
    assert manifest.path("900001", "hcp.data").endswith("data.nii.gz")


def test_bids_provider_rejects_ambiguous_entity_query(monkeypatch, tmp_path: Path):
    first = tmp_path / "sub-01" / "dwi" / "sub-01_dir-AP_run-1_dwi.nii.gz"
    second = tmp_path / "sub-01" / "dwi" / "sub-01_dir-AP_run-2_dwi.nii.gz"
    first.parent.mkdir(parents=True)
    first.touch()
    second.touch()

    class FakeLayout:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, **query):
            if query.get("direction") == "AP":
                return [str(first), str(second)]
            return []

        def get_subjects(self):
            return ["01"]

    monkeypatch.setitem(sys.modules, "bids", types.SimpleNamespace(BIDSLayout=FakeLayout))
    config = _config(tmp_path, ["sub-01"])
    config["input_layout"] = {
        "mode": "bids",
        "custom": {},
        "bids": {"validate": True, "ap": {"direction": "AP"}},
    }
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort(config, validate_content=False)
    assert caught.value.record.code == "INPUT_MATCH_AMBIGUOUS"


def test_mixed_automatic_shell_classification_fails(tmp_path: Path):
    _raw_subject(tmp_path, "single", shells=(0, 1000))
    _raw_subject(tmp_path, "multi", shells=(0, 1000, 2000))
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort(_config(tmp_path, ["single", "multi"]))
    assert caught.value.record.code == "INPUT_COHORT_HETEROGENEOUS"


def test_shell_classification_uses_the_complete_phase_pair(tmp_path: Path):
    _raw_subject(tmp_path, "split-shells", shells=(0, 1000))
    base = tmp_path / "split-shells" / "base"
    _image(base / "PA.nii.gz", (2, 2, 2, 3))
    (base / "PA.bval").write_text("0 1000 2000\n")
    (base / "PA.bvec").write_text("0 0 0\n0 0 0\n0 0 0\n")
    config = _config(tmp_path, ["split-shells"])
    # Series of different length are only legal outside the paired -rpe_all mode.
    config["dwi_preprocessing"]["rpe_mode"] = "split"
    manifest = resolve_input_cohort(config)
    assert manifest.multishell is True
    subject = manifest.subject("split-shells")
    assert subject.metadata["nonzero_shells"] == [1000, 2000]
    assert set(subject.metadata["dwi_acquisitions"]) == {"ap.nifti", "pa.nifti"}


def test_all_b0_gradient_tables_are_rejected(tmp_path: Path):
    _raw_subject(tmp_path, "all-b0", shells=(0, 0))
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort(_config(tmp_path, ["all-b0"]))
    assert caught.value.record.code == "INPUT_SUBJECT_INCOMPLETE"
    assert caught.value.details[0]["code"] == "INPUT_SEMANTIC_EMPTY"


def test_phase_pair_spatial_shape_mismatch_is_rejected(tmp_path: Path):
    _raw_subject(tmp_path, "grid-mismatch")
    _image(tmp_path / "grid-mismatch/base/PA.nii.gz", (3, 2, 2, 2))
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort(_config(tmp_path, ["grid-mismatch"]))
    assert caught.value.record.code == "INPUT_SUBJECT_INCOMPLETE"
    assert caught.value.details[0]["code"] == "INPUT_GRID_MISMATCH"


def _paired_failure(tmp_path: Path, subject: str) -> dict:
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort(_config(tmp_path, [subject]))
    assert caught.value.record.code == "INPUT_SUBJECT_INCOMPLETE"
    return caught.value.details[0]


def test_paired_mode_rejects_phase_series_of_different_length(tmp_path: Path):
    """Raw HCP series of unequal length: dwifslpreproc -rpe_all fails late in the job."""
    _raw_subject(tmp_path, "short-run", shells=(0, 1000))
    base = tmp_path / "short-run" / "base"
    _image(base / "PA.nii.gz", (2, 2, 2, 3))
    (base / "PA.bval").write_text("0 1000 1000\n")
    (base / "PA.bvec").write_text("0 1 0\n0 0 1\n0 0 0\n")
    detail = _paired_failure(tmp_path, "short-run")
    assert detail["code"] == "INPUT_PHASE_VOLUME_MISMATCH"
    assert "odd total" in detail["message"]


def test_paired_mode_rejects_an_even_total_with_unequal_halves(tmp_path: Path):
    """Raw HCP series of 191 + 269 volumes: MRtrix accepts the even total and mislabels volumes."""
    _raw_subject(tmp_path, "even-total", shells=(0, 1000))
    base = tmp_path / "even-total" / "base"
    _image(base / "PA.nii.gz", (2, 2, 2, 4))
    (base / "PA.bval").write_text("0 1000 1000 1000\n")
    (base / "PA.bvec").write_text("0 1 0 0\n0 0 1 0\n0 0 0 1\n")
    detail = _paired_failure(tmp_path, "even-total")
    assert detail["code"] == "INPUT_PHASE_VOLUME_MISMATCH"
    assert "wrong phase encoding" in detail["message"]


def test_paired_mode_rejects_equal_length_series_with_other_gradients(tmp_path: Path):
    _raw_subject(tmp_path, "unpaired", shells=(0, 1000))
    base = tmp_path / "unpaired" / "base"
    (base / "AP.bvec").write_text("0 1\n0 0\n0 0\n")
    (base / "PA.bvec").write_text("0 0\n0 1\n0 0\n")
    assert _paired_failure(tmp_path, "unpaired")["code"] == "INPUT_PHASE_GRADIENT_MISMATCH"


def test_quaternion_precision_header_fails_early_unless_accepted(tmp_path: Path):
    """A raw HCP header: the grid policy rejects the target parcellation late in the run."""
    affine = np.array(
        [[-1.2499096, 0.014658361, -0.0033340848, 90.0],
         [0.014971218, 1.1887329, -0.38625128, -40.0],
         [0.0013587795, 0.38626328, 1.1888225, -80.0],
         [0, 0, 0, 1]]
    )
    _raw_subject(tmp_path, "near-180", shells=(0, 1000))
    base = tmp_path / "near-180" / "base"
    for phase in ("AP", "PA"):
        image = nib.Nifti1Image(np.zeros((2, 2, 2, 2), dtype=np.float32), affine)
        image.set_sform(affine, 1)
        image.set_qform(affine, 1)
        nib.save(image, base / f"{phase}.nii.gz")
    detail = _paired_failure(tmp_path, "near-180")
    assert detail["code"] == "INPUT_QFORM_SFORM_CONFLICT"
    assert "float32-quaternion encoding" in detail["message"]
    config = _config(tmp_path, ["near-180"])
    config["quality_control"] = {"qform_quaternion_precision": "accept"}
    assert resolve_input_cohort(config).subjects == ("near-180",)


def test_acquisition_failures_stop_before_compute(tmp_path: Path):
    """A reversed series that holds only b=0 volumes cannot run in the paired mode."""
    _raw_subject(tmp_path, "b0-reverse", shells=(0, 1000))
    base = tmp_path / "b0-reverse" / "base"
    (base / "AP.json").write_text('{"TotalReadoutTime": 0.05, "PhaseEncodingDirection": "j-"}\n')
    (base / "PA.json").write_text('{"TotalReadoutTime": 0.05, "PhaseEncodingDirection": "j-"}\n')
    detail = _paired_failure(tmp_path, "b0-reverse")
    assert detail["code"] == "INPUT_PHASE_ENCODING_NOT_OPPOSED"
    (base / "PA.json").write_text('{"TotalReadoutTime": 0.05, "PhaseEncodingDirection": "j"}\n')
    resolve_input_cohort(_config(tmp_path, ["b0-reverse"]))
    _image(base / "T1.nii.gz", (2, 2, 2, 3))
    assert _paired_failure(tmp_path, "b0-reverse")["code"] == "INPUT_T1_NOT_3D"


# --------------------------------------------------------------------------- skip an unfit subject


def _short_reverse_series(root: Path, subject: str) -> None:
    """A raw HCP subject in miniature: AP 2 volumes, PA 3."""
    _raw_subject(root, subject, shells=(0, 1000))
    base = root / subject / "base"
    _image(base / "PA.nii.gz", (2, 2, 2, 3))
    (base / "PA.bval").write_text("0 1000 1000\n")
    (base / "PA.bvec").write_text("0 1 0\n0 0 1\n0 0 0\n")


def test_unfit_subject_is_left_out_and_reported_and_the_cohort_continues(tmp_path: Path):
    from neurosnake.inputs import resolve_input_cohort_with_skips

    _raw_subject(tmp_path, "fit-a")
    _short_reverse_series(tmp_path, "short-run")
    _raw_subject(tmp_path, "fit-b")

    manifest, skipped = resolve_input_cohort_with_skips(_config(tmp_path, ["fit-a", "short-run", "fit-b"]))

    assert manifest.subjects == ("fit-a", "fit-b")
    assert set(manifest.subject_manifests) == {"fit-a", "fit-b"}
    (issue,) = skipped
    assert issue["subject"] == "short-run"
    assert issue["code"] == "INPUT_PHASE_VOLUME_MISMATCH"
    assert issue["details"]["volume_counts"] == {"ap.nifti": 2, "pa.nifti": 3}
    # The sealed manifest reloads: the Snakefile takes its subjects from it.
    from neurosnake.inputs import CohortInputManifest

    assert CohortInputManifest.from_dict(manifest.as_dict()).subjects == ("fit-a", "fit-b")


def test_strict_resolution_still_refuses_the_same_cohort(tmp_path: Path):
    """The Snakefile's own fallback and every caller that did not ask for skips keep the old contract."""
    _raw_subject(tmp_path, "fit-a")
    _short_reverse_series(tmp_path, "short-run")
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort(_config(tmp_path, ["fit-a", "short-run"]))
    assert caught.value.record.code == "INPUT_SUBJECT_INCOMPLETE"
    assert [issue["code"] for issue in caught.value.details] == ["INPUT_PHASE_VOLUME_MISMATCH"]


def test_no_manifest_when_every_subject_is_unfit(tmp_path: Path):
    from neurosnake.inputs import resolve_input_cohort_with_skips

    _short_reverse_series(tmp_path, "short-run")
    manifest, skipped = resolve_input_cohort_with_skips(_config(tmp_path, ["short-run"]))
    assert manifest is None
    assert [issue["subject"] for issue in skipped] == ["short-run"]


def test_a_missing_file_is_not_skipped_even_beside_a_skippable_subject(tmp_path: Path):
    from neurosnake.inputs import resolve_input_cohort_with_skips

    _raw_subject(tmp_path, "fit-a")
    _short_reverse_series(tmp_path, "short-run")
    (tmp_path / "incomplete" / "base").mkdir(parents=True)
    with pytest.raises(PreflightError) as caught:
        resolve_input_cohort_with_skips(_config(tmp_path, ["fit-a", "short-run", "incomplete"]))
    assert caught.value.record.code == "INPUT_SUBJECT_INCOMPLETE"
    assert {issue["subject"] for issue in caught.value.details} == {"short-run", "incomplete"}


def test_cohort_checks_use_only_the_subjects_that_remain(tmp_path: Path):
    """A skipped multishell subject must not make a single-shell cohort heterogeneous."""
    from neurosnake.inputs import resolve_input_cohort_with_skips

    _raw_subject(tmp_path, "single")
    _raw_subject(tmp_path, "multi-short", shells=(0, 1000, 2000))
    base = tmp_path / "multi-short" / "base"
    _image(base / "PA.nii.gz", (2, 2, 2, 4))
    (base / "PA.bval").write_text("0 1000 2000 2000\n")
    (base / "PA.bvec").write_text("0 1 0 0\n0 0 1 0\n0 0 0 1\n")

    manifest, skipped = resolve_input_cohort_with_skips(_config(tmp_path, ["single", "multi-short"]))

    assert manifest.subjects == ("single",) and manifest.multishell is False
    assert [issue["code"] for issue in skipped] == ["INPUT_PHASE_VOLUME_MISMATCH"]


def test_precision_class_qform_is_skipped_under_error_and_kept_under_accept(tmp_path: Path):
    from neurosnake.inputs import resolve_input_cohort_with_skips

    affine = np.array(
        [[-1.2499096, 0.014658361, -0.0033340848, 90.0],
         [0.014971218, 1.1887329, -0.38625128, -40.0],
         [0.0013587795, 0.38626328, 1.1888225, -80.0],
         [0, 0, 0, 1]]
    )
    _raw_subject(tmp_path, "regular")
    _raw_subject(tmp_path, "near-180")
    for phase in ("AP", "PA"):
        image = nib.Nifti1Image(np.zeros((2, 2, 2, 2), dtype=np.float32), affine)
        image.set_sform(affine, 1)
        image.set_qform(affine, 1)
        nib.save(image, tmp_path / "near-180" / "base" / f"{phase}.nii.gz")
    config = _config(tmp_path, ["regular", "near-180"])

    manifest, skipped = resolve_input_cohort_with_skips(config)
    assert manifest.subjects == ("regular",)
    assert [(issue["subject"], issue["code"]) for issue in skipped] == [("near-180", "INPUT_QFORM_SFORM_CONFLICT")]
    assert skipped[0]["details"]["relation"] == "quaternion_precision"

    config["quality_control"] = {"qform_quaternion_precision": "accept"}
    manifest, skipped = resolve_input_cohort_with_skips(config)
    assert manifest.subjects == ("regular", "near-180") and skipped == []
