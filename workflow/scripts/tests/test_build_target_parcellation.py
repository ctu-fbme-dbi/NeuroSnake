import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from snakemake.io import Namedlist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_target_parcellation import (  # noqa: E402
    _resolve_p3_raw_maps,
    _run_from_snakemake,
    build_target_parcellation,
    compute_target_parcellation,
)
from neurosnake.fsl_provenance import (  # noqa: E402
    build_fsl_probtrackx_argv,
    build_fsl_identity,
    capture_fsl_probtrackx_input_state,
    write_fsl_probtrackx_receipt,
)


def test_probabilities_labels_margin_and_entropy():
    raw = np.array(
        [
            [[[8.0, 1.0, 0.0, 2.0]]],
            [[[2.0, 9.0, 0.0, 2.0]]],
        ]
    )
    result = compute_target_parcellation(raw, np.ones((1, 1, 4)))

    np.testing.assert_allclose(result["probabilities"][:, 0, 0, 0], [0.8, 0.2])
    np.testing.assert_allclose(result["margin"][0, 0, :2], [0.6, 0.8])
    assert result["indexed"].tolist() == [[[1, 2, 0, 0]]]
    assert result["assignment_state"].ravel().tolist()[-2:] == [1, 3]
    assert result["entropy"][0, 0, 0] > 0
    assert result["entropy"][0, 0, 2] == 0


def test_thresholds_and_seed_support():
    raw = np.array([[[[8.0, 6.0]]], [[[2.0, 4.0]]]])
    result = compute_target_parcellation(
        raw,
        np.array([[[1, 0]]]),
        minimum_dominant_probability=0.75,
        minimum_margin=0.5,
    )
    assert result["indexed"].tolist() == [[[1, 0]]]
    assert result["total"].tolist() == [[[10.0, 0.0]]]


def test_negative_and_nonfinite_values_fail():
    seed = np.ones((1, 1, 1))
    with pytest.raises(ValueError, match="negative"):
        compute_target_parcellation(np.array([[[[-1.0]]], [[[1.0]]]]), seed)
    with pytest.raises(ValueError, match="NaN"):
        compute_target_parcellation(np.array([[[[np.nan]]], [[[1.0]]]]), seed)


def _write_image(path, data, affine=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(
            np.asarray(data, dtype=np.float32), np.eye(4) if affine is None else affine
        ),
        path,
    )


def _write_weighted_fsl_competitive_fixture(tmp_path, map_values):
    root = tmp_path / "S1"
    result_dir = (
        root
        / "fsl_tract"
        / "tractography_st_left_ants_competitive_weight-unit_results"
    )
    run_dir = (
        root / "fsl_tract" / "tractography_st_left_ants_competitive_weight-unit"
    )
    target_dir = root / "masks_dwi" / "target_left" / "thalamus"
    run_dir.mkdir(parents=True)
    result_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)

    seed = root / "masks_dwi" / "seed_masks" / "seed_left.nii.gz"
    avoid = root / "masks_dwi" / "exclusion_masks" / "avoid.nii.gz"
    brain = root / "masks" / "brain.nii.gz"
    _write_image(seed, np.ones_like(map_values[0]))
    _write_image(avoid, np.zeros_like(map_values[0]))
    _write_image(brain, np.ones_like(map_values[0]))

    targets = []
    maps = []
    for target_id, values in zip(("motor", "visual"), map_values, strict=True):
        target = target_dir / f"mask_{target_id}_L.nii.gz"
        output_map = run_dir / f"seeds_to_{target.name}"
        _write_image(target, np.ones_like(values))
        _write_image(output_map, values)
        targets.append(target)
        maps.append(output_map)

    target_list = root / "fsl_tract" / "targets" / "left_ants_targets.txt"
    target_list.parent.mkdir(parents=True)
    target_list.write_text("".join(f"{path}\n" for path in targets))
    target_map = target_list.with_name("left_ants_target_map.tsv")
    target_map.write_text(
        "seed_basename\tcompartment\ttarget_path\n"
        + "".join(
            f"seeds_to_{path.name}\tthalamus\t{path}\n" for path in targets
        )
    )
    output_seeds = run_dir / "output_seeds.txt"
    output_seeds.write_text("".join(f"{path}\n" for path in maps))
    bedpostx = root / "bedpostx_gpu"
    bedpostx.mkdir()
    (bedpostx / "merged_f1samples.nii.gz").write_bytes(b"bedpostx")

    receipt = result_dir / "fsl_probtrackx_receipt.json"
    identity = build_fsl_identity(
        subject="S1",
        hemisphere="left",
        registration_backend="ants",
        tractography_type="st",
        mode="competitive",
        mode_suffix="_competitive_weight-unit",
        connectivity_weighting="unit",
        raw_unit="probtrackx_unit_sample_contribution",
        compartment_scope="all",
    )
    source_state_pre = capture_fsl_probtrackx_input_state(
        artifact_root=root,
        target_list_path=target_list,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bedpostx,
        target_map_path=target_map,
    )
    probtrackx_argv = build_fsl_probtrackx_argv(
        artifact_root=root,
        random_seed=42,
        weighting="unit",
        run_dir=run_dir,
        target_list_path=target_list,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bedpostx,
    )
    write_fsl_probtrackx_receipt(
        receipt,
        artifact_root=root,
        identity=identity,
        configured_compartments=["thalamus"],
        random_seed=42,
        run_dir=run_dir,
        output_seeds_path=output_seeds,
        target_list_path=target_list,
        map_paths=maps,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bedpostx,
        source_state_pre=source_state_pre,
        probtrackx_argv=probtrackx_argv,
        target_map_path=target_map,
    )
    return seed, maps, receipt


def test_build_writes_generated_manifest_and_outputs(tmp_path):
    seed, raw_maps, producer_receipt = _write_weighted_fsl_competitive_fixture(
        tmp_path,
        (
            np.array([[[8.0]], [[1.0]]]),
            np.array([[[2.0]], [[9.0]]]),
        ),
    )

    rows = [
        {
            "compartment": "thalamus",
            "source_target_id": "mask_motor_L",
            "comparison_target_id": "mask_motor",
            "source_mask_path": "/masks/mask_motor_L.nii.gz",
        },
        {
            "compartment": "thalamus",
            "source_target_id": "mask_visual_L",
            "comparison_target_id": "mask_visual",
            "source_mask_path": "/masks/mask_visual_L.nii.gz",
        },
    ]
    out = tmp_path / "target_parcellation"
    build_target_parcellation(
        raw_map_paths=raw_maps,
        target_rows=rows,
        seed_mask_path=seed,
        out_dir=out,
        hemisphere="left",
        engine="fsl",
        registration_backend="ants",
        mode="competitive",
        subject="S1",
        connectivity_weighting="unit",
        raw_unit="probtrackx_unit_sample_contribution",
        upstream_evidence=[
            ("upstream:fsl_producer_receipt", producer_receipt)
        ],
        random_seed=42,
    )

    label = np.asarray(nib.load(out / "left_targets_indexed_voxels.nii.gz").dataobj)
    assert label.ravel().tolist() == [1, 2]
    assert (out / "left_target_entropy.nii.gz").is_file()
    state = np.asarray(nib.load(out / "left_target_assignment_state.nii.gz").dataobj)
    assert set(np.unique(state)) == {6}
    codebook = json.loads((out / "assignment_state_codebook.json").read_text())
    assert codebook["state_codes"]["3"] == "unassigned_tie"
    receipt = json.loads((out / ".complete").read_text())
    assert receipt["schema_version"] == "neurosnake-target-parcellation-receipt.v1"
    assert receipt["status"] == "complete"
    assert receipt["random_seed"] == 42
    assert receipt["artifact_identity"]["subject"] == "S1"
    with (out / "target_manifest.tsv").open() as handle:
        manifest = list(csv.DictReader(handle, delimiter="\t"))
    assert [row["comparison_target_id"] for row in manifest] == [
        "mask_motor",
        "mask_visual",
    ]
    assert [row["index"] for row in manifest] == ["1", "2"]
    assert {row["manifest_schema_version"] for row in manifest} == {
        "neurosnake-target-manifest-v3"
    }
    assert {row["connectivity_weighting"] for row in manifest} == {"unit"}
    assert {row["raw_unit"] for row in manifest} == {
        "probtrackx_unit_sample_contribution"
    }
    assert {row["assignment_contract_version"] for row in manifest} == {
        "neurosnake-categorical-assignment-v1"
    }
    assert {row["tie_policy"] for row in manifest} == {"unassigned"}
    assert {row["tie_tolerance"] for row in manifest} == {"1e-07"}
    assert {row["tie_comparison"] for row in manifest} == {"inclusive"}
    provenance = json.loads((out / "target_parcellation_provenance.json").read_text())
    assert provenance["manifest_schema_version"] == "neurosnake-target-manifest-v3"
    assert provenance["connectivity_weighting"] == "unit"
    assert provenance["tie_policy"] == "unassigned"
    assert provenance["tie_comparison"] == "inclusive"
    assert provenance["source_inputs_stable"] is True
    assert provenance["random_seed"] == 42
    assert provenance["source_inputs_pre"] == provenance["source_inputs_post"]
    assert provenance["result_files"]["ledger_sha256"] == receipt[
        "result_ledger_sha256"
    ]
    assert {row["p3_seal_path"] for row in manifest} == {""}
    assert {row["p3_seal_sha256"] for row in manifest} == {""}
    assert all(row["source_raw_sha256"] for row in manifest)
    copied_receipt = out / "upstream_receipts" / producer_receipt.name
    assert copied_receipt.read_bytes() == producer_receipt.read_bytes()
    assert "upstream:fsl_producer_receipt" in {
        row["role"] for row in provenance["source_inputs_pre"]["files"]
    }
    assert "upstream_receipts/fsl_probtrackx_receipt.json" in {
        row["path"] for row in provenance["result_files"]["files"]
    }


def test_weighted_fsl_target_fails_closed_on_receipt_omission_order_or_tamper(
    tmp_path,
):
    seed, raw_maps, producer_receipt = _write_weighted_fsl_competitive_fixture(
        tmp_path,
        (
            np.array([[[8.0]], [[1.0]]]),
            np.array([[[2.0]], [[9.0]]]),
        ),
    )
    rows = [
        {
            "compartment": "thalamus",
            "source_target_id": "mask_motor_L",
            "comparison_target_id": "mask_motor",
        },
        {
            "compartment": "thalamus",
            "source_target_id": "mask_visual_L",
            "comparison_target_id": "mask_visual",
        },
    ]

    def build(*, maps=raw_maps, evidence=(), random_seed=42):
        return build_target_parcellation(
            raw_map_paths=maps,
            target_rows=rows,
            seed_mask_path=seed,
            out_dir=tmp_path / "rejected",
            hemisphere="left",
            engine="fsl",
            registration_backend="ants",
            mode="competitive",
            subject="S1",
            connectivity_weighting="unit",
            raw_unit="probtrackx_unit_sample_contribution",
            upstream_evidence=evidence,
            random_seed=random_seed,
        )

    with pytest.raises(ValueError, match="exact ordered producer receipt set"):
        build()
    with pytest.raises(ValueError, match="exact ordered producer receipt set"):
        build(evidence=[("upstream:wrong_receipt", producer_receipt)])
    with pytest.raises(ValueError, match="differ.*caller-declared inputs"):
        build(
            maps=list(reversed(raw_maps)),
            evidence=[("upstream:fsl_producer_receipt", producer_receipt)],
        )
    with pytest.raises(ValueError, match="command/config contract changed"):
        build(
            evidence=[("upstream:fsl_producer_receipt", producer_receipt)],
            random_seed=41,
        )

    payload = json.loads(producer_receipt.read_text())
    payload["command_contract"]["nsamples"] = 1
    producer_receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="payload hash mismatch"):
        build(evidence=[("upstream:fsl_producer_receipt", producer_receipt)])


def test_build_preserves_legacy_v2_identity_when_weighting_is_omitted(tmp_path):
    seed = tmp_path / "seed.nii.gz"
    one = tmp_path / "one.nii.gz"
    two = tmp_path / "two.nii.gz"
    _write_image(seed, np.ones((1, 1, 1)))
    _write_image(one, np.array([[[2.0]]]))
    _write_image(two, np.array([[[1.0]]]))
    rows = [
        {"compartment": "x", "source_target_id": "a", "comparison_target_id": "a"},
        {"compartment": "x", "source_target_id": "b", "comparison_target_id": "b"},
    ]

    out = tmp_path / "legacy"
    build_target_parcellation(
        raw_map_paths=[one, two],
        target_rows=rows,
        seed_mask_path=seed,
        out_dir=out,
        hemisphere="left",
        engine="fsl",
        registration_backend="ants",
        mode="competitive",
        raw_unit="probtrackx_samples",
        minimum_total_connectivity=1.5,
    )

    with (out / "target_manifest.tsv").open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        manifest = list(reader)
        fields = set(reader.fieldnames or ())
    assert {row["manifest_schema_version"] for row in manifest} == {
        "neurosnake-target-manifest-v2"
    }
    assert "connectivity_weighting" not in fields
    provenance = json.loads((out / "target_parcellation_provenance.json").read_text())
    assert provenance["manifest_schema_version"] == "neurosnake-target-manifest-v2"
    assert "connectivity_weighting" not in provenance
    assert provenance["minimum_total_connectivity"] == 1.5
    assert {row["minimum_total_connectivity"] for row in manifest} == {"1.5"}


@pytest.mark.parametrize(
    ("weighting", "raw_unit"),
    [
        ("unit", "probtrackx_unit_sample_contribution"),
        ("path_length", "probtrackx_path_distance_weighted_contribution"),
    ],
)
def test_direct_weighted_build_rejects_nonzero_minimum_total_connectivity(
    tmp_path,
    weighting,
    raw_unit,
):
    rows = [
        {"compartment": "x", "source_target_id": "a", "comparison_target_id": "a"},
        {"compartment": "x", "source_target_id": "b", "comparison_target_id": "b"},
    ]

    with pytest.raises(ValueError, match="raw FSL and MRtrix engine units"):
        build_target_parcellation(
            raw_map_paths=[tmp_path / "missing-a.nii.gz", tmp_path / "missing-b.nii.gz"],
            target_rows=rows,
            seed_mask_path=tmp_path / "missing-seed.nii.gz",
            out_dir=tmp_path / "weighted",
            hemisphere="left",
            engine="fsl",
            registration_backend="ants",
            mode="competitive",
            subject="S1",
            connectivity_weighting=weighting,
            raw_unit=raw_unit,
            minimum_total_connectivity=1,
        )


def test_affine_mismatch_fails(tmp_path):
    seed = tmp_path / "seed.nii.gz"
    one = tmp_path / "one.nii.gz"
    two = tmp_path / "two.nii.gz"
    _write_image(seed, np.ones((1, 1, 1)))
    _write_image(one, np.ones((1, 1, 1)))
    shifted = np.eye(4)
    shifted[0, 3] = 2
    _write_image(two, np.ones((1, 1, 1)), shifted)
    rows = [
        {"compartment": "x", "source_target_id": "a", "comparison_target_id": "a"},
        {"compartment": "x", "source_target_id": "b", "comparison_target_id": "b"},
    ]
    with pytest.raises(ValueError, match="Grid mismatch"):
        build_target_parcellation(
            raw_map_paths=[one, two],
            target_rows=rows,
            seed_mask_path=seed,
            out_dir=tmp_path / "out",
            hemisphere="left",
            engine="fsl",
            registration_backend="ants",
            mode="competitive",
            raw_unit="probtrackx_samples",
        )


def test_resolve_p3_raw_maps_uses_first_hit_attempt_maps_in_manifest_order(
    tmp_path,
):
    target_ids = [
        "motor",
        "occipital",
        "parietal",
        "prefrontal",
        "premotor",
        "somatosensory",
        "temporal",
    ]
    target_maps = {}
    for target_id in target_ids:
        path = tmp_path / f"{target_id}.unit_hit_over_attempts.nii.gz"
        path.write_bytes(b"map")
        arc_path = tmp_path / f"{target_id}.first_hit_arc_sum_over_attempts_mm.nii.gz"
        arc_path.write_bytes(b"arc-map")
        target_maps[target_id] = {
            "unit_hit_over_attempts": path.name,
            "first_hit_arc_sum_over_attempts_mm": arc_path.name,
        }
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "p3-production-analysis.result.v2",
                "target_ids": target_ids,
                "output_manifest": {"target_maps": target_maps},
            }
        )
    )
    rows = [
        {
            "compartment": "thalamus",
            "source_target_id": f"mask_{target_id}_L",
            "comparison_target_id": f"mask_{target_id}",
        }
        for target_id in target_ids
    ]

    resolved = _resolve_p3_raw_maps(tmp_path, rows, "unit")

    assert [path.name for path in resolved] == [
        f"{target_id}.unit_hit_over_attempts.nii.gz" for target_id in target_ids
    ]

    path_length = _resolve_p3_raw_maps(tmp_path, rows, "path_length")
    assert [path.name for path in path_length] == [
        f"{target_id}.first_hit_arc_sum_over_attempts_mm.nii.gz"
        for target_id in target_ids
    ]


def test_resolve_p3_raw_maps_rejects_target_order_drift(tmp_path):
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "p3-production-analysis.result.v2",
                "target_ids": ["occipital", "motor"],
                "output_manifest": {"target_maps": {}},
            }
        )
    )
    rows = [
        {
            "compartment": "thalamus",
            "source_target_id": "mask_motor_L",
            "comparison_target_id": "mask_motor",
        },
        {
            "compartment": "thalamus",
            "source_target_id": "mask_occipital_L",
            "comparison_target_id": "mask_occipital",
        },
    ]

    with pytest.raises(ValueError, match="target order"):
        _resolve_p3_raw_maps(tmp_path, rows, "unit")


def test_resolve_p3_raw_maps_rejects_dynamic_bundle_for_frozen_thalamus(tmp_path):
    target_ids = [
        "motor",
        "occipital",
        "parietal",
        "prefrontal",
        "premotor",
        "somatosensory",
        "temporal",
    ]
    target_maps = {}
    for target_id in target_ids:
        path = tmp_path / f"{target_id}.unit_hit_over_attempts.nii.gz"
        path.write_bytes(b"map")
        target_maps[target_id] = {"unit_hit_over_attempts": path.name}
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "p3-production-analysis.result.v3",
                "target_contract": "dynamic",
                "target_ids": target_ids,
                "output_manifest": {"target_maps": target_maps},
            }
        )
    )
    rows = [
        {
            "compartment": "thalamus",
            "source_target_id": f"mask_{target_id}_L",
            "comparison_target_id": f"mask_{target_id}",
        }
        for target_id in target_ids
    ]

    with pytest.raises(ValueError, match="frozen v2"):
        _resolve_p3_raw_maps(tmp_path, rows, "unit")


def test_snakemake_named_singleton_p3_bundle_is_not_split(tmp_path):
    bundle = tmp_path / "p3_postanalysis"
    bundle.mkdir()
    seed = tmp_path / "seed.nii.gz"
    _write_image(seed, np.ones((2, 1, 1)))
    rows = []
    target_maps = {}
    for target_id, values in (
        ("motor", np.array([[[8.0]], [[1.0]]])),
        ("visual", np.array([[[2.0]], [[9.0]]])),
    ):
        path = bundle / f"{target_id}.unit_hit_over_attempts.nii.gz"
        _write_image(path, values)
        target_maps[target_id] = {"unit_hit_over_attempts": path.name}
        rows.append(
            {
                "compartment": "thalamus",
                "source_target_id": f"mask_{target_id}_L",
                "comparison_target_id": f"mask_{target_id}",
            }
        )
    (bundle / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "p3-production-analysis.result.v2",
                "target_contract": "frozen-thalamus",
                "target_ids": ["motor", "visual"],
                "output_manifest": {"target_maps": target_maps},
            }
        )
    )

    inputs = Namedlist(toclone=[str(bundle), str(seed)])
    inputs._set_name("raw_maps", 0)
    inputs._set_name("seed", 1)
    assert isinstance(inputs.raw_maps, str)

    out_dir = tmp_path / "target_parcellation"
    with pytest.raises(ValueError, match="exactly one P3 seal"):
        _run_from_snakemake(
            SimpleNamespace(
                input=inputs,
                output=SimpleNamespace(out_dir=str(out_dir)),
                params=SimpleNamespace(
                    target_rows=rows,
                    mode="competitive",
                    connectivity_weighting="unit",
                    raw_unit="mrtrix_first_union_unit_hit_per_attempt",
                    minimum_total_connectivity=0.0,
                    minimum_dominant_probability=None,
                    minimum_margin=None,
                    tie_tolerance=1e-7,
                ),
                wildcards=SimpleNamespace(
                    subject="S1",
                    hemisphere="left",
                    engine="mrtrix",
                    alg="ants",
                ),
            )
        )
