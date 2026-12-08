import json
import os
from pathlib import Path

import pytest
import neurosnake.fsl_provenance as fsl_provenance

from neurosnake.fsl_provenance import (
    FSL_COMPARTMENT_BUNDLE_SCHEMA,
    FSL_PROBTRACKX_RECEIPT_SCHEMA,
    FSL_RAW_COMPARTMENT_RECEIPT_SCHEMA,
    build_fsl_compartment_derivation_contract,
    build_fsl_identity,
    build_fsl_probtrackx_argv,
    capture_fsl_probtrackx_input_state,
    capture_fsl_raw_compartment_source_state,
    create_fsl_raw_compartment_candidate,
    resolve_probtrackx_map_inventory,
    seal_fsl_compartment_bundle,
    verify_fsl_compartment_bundle,
    verify_fsl_probtrackx_receipt,
    verify_fsl_raw_compartment_receipt,
    write_fsl_compartment_manifest,
    write_fsl_probtrackx_output_inventory,
    write_fsl_probtrackx_receipt,
    write_fsl_raw_compartment_receipt,
)
from neurosnake.weighting import raw_unit_id


COMPARTMENTS = ("matrix", "striosome")


def _write(path: Path, value: str = "fixture\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


def _identity(
    weighting="unit",
    *,
    tractography_type="st",
    mode="competitive",
    scope=None,
):
    return build_fsl_identity(
        subject="sub-01",
        hemisphere="left",
        registration_backend="ants",
        tractography_type=tractography_type,
        mode=mode,
        mode_suffix=f"_{mode}_weight-{weighting}",
        connectivity_weighting=weighting,
        raw_unit=raw_unit_id("fsl", weighting),
        compartment_scope=scope,
    )


def _producer_fixture(
    tmp_path: Path,
    *,
    weighting="unit",
    tractography_type="st",
    mode="competitive",
    scope="all",
):
    root = tmp_path / "outputs" / "sub-01"
    root.mkdir(parents=True)
    seed = _write(root / "masks_dwi/seed_masks/seed.nii.gz", "seed")
    avoid = _write(root / "masks_dwi/exclusion_masks/avoid.nii.gz", "avoid")
    brain = _write(root / "masks_dwi/brain_mask.nii.gz", "brain")
    bedpostx = root / "bedpostx_gpu"
    _write(bedpostx / "merged_th1samples.nii.gz", "theta")
    _write(bedpostx / "merged_ph1samples.nii.gz", "phi")
    _write(bedpostx / "commands.txt", "not selected")

    suffix = f"_{mode}_weight-{weighting}"
    run_name = f"tractography_{tractography_type}_left"
    if mode == "independent":
        run_name += f"_{scope}"
    run_name += f"_ants{suffix}"
    run_dir = root / "fsl_tract" / run_name
    run_dir.mkdir(parents=True)
    result_dir = root / "fsl_tract" / (
        f"tractography_{tractography_type}_left_ants{suffix}_results"
    )

    selected_compartments = COMPARTMENTS if mode == "competitive" else (scope,)
    if tractography_type == "ct":
        target_names = [
            f"left_{compartment}_ants_composite_target.nii.gz"
            for compartment in selected_compartments
        ]
    elif mode == "competitive":
        target_names = ["motor.nii.gz", "sensory.nii.gz"]
    else:
        target_names = [f"{scope}_one.nii.gz", f"{scope}_two.nii.gz"]
    targets = [
        _write(root / "masks_dwi" / "targets" / name, f"target:{name}")
        for name in target_names
    ]
    target_list = _write(
        root / "fsl_tract/targets/targets.txt",
        "".join(f"{target}\n" for target in targets),
    )
    target_map = None
    if tractography_type == "st" and mode == "competitive":
        target_map = root / "fsl_tract/targets/target_map.tsv"
        rows = ["seed_basename\tcompartment\ttarget_path\n"]
        for target, compartment in zip(targets, COMPARTMENTS, strict=True):
            rows.append(
                f"seeds_to_{target.name}\t{compartment}\t{target}\n"
            )
        _write(target_map, "".join(rows))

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
        random_seed=17,
        weighting=weighting,
        run_dir=run_dir,
        target_list_path=target_list,
        seed_path=seed,
        avoid_path=avoid,
        brain_mask_path=brain,
        bedpostx_path=bedpostx,
    )
    maps = [
        _write(run_dir / f"seeds_to_{target.name}", f"map:{target.name}")
        for target in targets
    ]
    output_seeds = run_dir / "output_seeds.txt"
    write_fsl_probtrackx_output_inventory(
        output_seeds,
        run_dir=run_dir,
        target_list_path=target_list,
    )

    receipt_name = (
        "fsl_probtrackx_receipt.json"
        if mode == "competitive"
        else f"fsl_probtrackx_receipt_{scope}.json"
    )
    receipt = result_dir / receipt_name
    identity = _identity(
        weighting,
        tractography_type=tractography_type,
        mode=mode,
        scope=scope,
    )
    write_fsl_probtrackx_receipt(
        receipt,
        artifact_root=root,
        identity=identity,
        configured_compartments=COMPARTMENTS,
        random_seed=17,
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
    return {
        "root": root,
        "run_dir": run_dir,
        "result_dir": result_dir,
        "receipt": receipt,
        "identity": identity,
        "targets": targets,
        "target_list": target_list,
        "target_map": target_map,
        "maps": maps,
        "output_seeds": output_seeds,
        "seed": seed,
        "avoid": avoid,
        "brain": brain,
        "bedpostx": bedpostx,
        "source_state_pre": source_state_pre,
        "probtrackx_argv": probtrackx_argv,
    }


@pytest.mark.parametrize(
    ("weighting", "flag"),
    [("unit", ""), ("path_length", "--pd")],
)
def test_receipt_binds_weighting_command_and_exact_st_maps(tmp_path, weighting, flag):
    fixture = _producer_fixture(tmp_path, weighting=weighting)
    value = json.loads(fixture["receipt"].read_text())

    assert value["schema_version"] == FSL_PROBTRACKX_RECEIPT_SCHEMA
    assert value["command_contract"]["path_distribution_flag"] == flag
    assert value["command_contract"]["argv"] == list(
        fixture["probtrackx_argv"]
    )
    assert value["command_contract"]["path_distribution_flag_present"] == bool(
        flag
    )
    assert value["causal_inputs"]["pre"] == value["causal_inputs"]["post"]
    assert [row["basename"] for row in value["probtrackx_outputs"]["maps"]] == [
        "seeds_to_motor.nii.gz",
        "seeds_to_sensory.nii.gz",
    ]
    verified = verify_fsl_probtrackx_receipt(
        fixture["receipt"],
        artifact_root=fixture["root"],
        expected_identity=fixture["identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
        expected_map_paths=fixture["maps"],
    )
    assert verified.map_paths_by_compartment == {
        "matrix": (fixture["maps"][0].resolve(),),
        "striosome": (fixture["maps"][1].resolve(),),
    }


@pytest.mark.parametrize("mode", ["competitive", "independent"])
def test_ct_receipt_enforces_exact_composite_target_names(tmp_path, mode):
    scope = "all" if mode == "competitive" else "matrix"
    fixture = _producer_fixture(
        tmp_path,
        tractography_type="ct",
        mode=mode,
        scope=scope,
    )
    verified = verify_fsl_probtrackx_receipt(
        fixture["receipt"],
        artifact_root=fixture["root"],
        expected_identity=fixture["identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
    )
    expected = COMPARTMENTS if mode == "competitive" else ("matrix",)
    assert tuple(verified.map_paths_by_compartment) == expected


def test_inventory_rejects_duplicate_output_rows(tmp_path):
    fixture = _producer_fixture(tmp_path)
    path = fixture["maps"][0]
    fixture["output_seeds"].write_text(f"{path}\n{path}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate rows"):
        resolve_probtrackx_map_inventory(
            fixture["output_seeds"],
            fixture["target_list"],
            fixture["run_dir"],
        )


def test_inventory_rejects_escaped_map_even_with_expected_basename(tmp_path):
    fixture = _producer_fixture(tmp_path)
    escaped = _write(
        fixture["root"] / fixture["maps"][0].name,
        "escaped",
    )
    fixture["output_seeds"].write_text(
        f"{escaped}\n{fixture['maps'][1]}\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="nested or escapes"):
        resolve_probtrackx_map_inventory(
            fixture["output_seeds"],
            fixture["target_list"],
            fixture["run_dir"],
        )


def test_inventory_rejects_symlink_map(tmp_path):
    fixture = _producer_fixture(tmp_path)
    original = fixture["maps"][0]
    backing = _write(fixture["run_dir"] / "backing.nii.gz", "backing")
    original.unlink()
    original.symlink_to(backing)

    with pytest.raises(ValueError, match="non-symlink"):
        resolve_probtrackx_map_inventory(
            fixture["output_seeds"],
            fixture["target_list"],
            fixture["run_dir"],
        )


def test_inventory_rejects_missing_and_unexpected_exact_names(tmp_path):
    fixture = _producer_fixture(tmp_path)
    wrong = _write(fixture["run_dir"] / "seeds_to_wrong.nii.gz", "wrong")
    fixture["output_seeds"].write_text(
        f"{wrong}\n{fixture['maps'][1]}\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="missing=.*motor.*extra=.*wrong"):
        resolve_probtrackx_map_inventory(
            fixture["output_seeds"],
            fixture["target_list"],
            fixture["run_dir"],
        )


def test_receipt_verifier_rejects_identity_replay_and_source_tamper(tmp_path):
    fixture = _producer_fixture(tmp_path)
    wrong_identity = dict(fixture["identity"])
    wrong_identity["hemisphere"] = "right"
    with pytest.raises(ValueError, match="differs from caller"):
        verify_fsl_probtrackx_receipt(
            fixture["receipt"],
            artifact_root=fixture["root"],
            expected_identity=wrong_identity,
            expected_compartments=COMPARTMENTS,
            expected_random_seed=17,
        )

    fixture["maps"][0].write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="hash/size mismatch"):
        verify_fsl_probtrackx_receipt(
            fixture["receipt"],
            artifact_root=fixture["root"],
            expected_identity=fixture["identity"],
            expected_compartments=COMPARTMENTS,
            expected_random_seed=17,
        )


def test_valid_producer_receipt_rejects_wrong_expected_seed(tmp_path):
    fixture = _producer_fixture(tmp_path)

    with pytest.raises(ValueError, match="command/config contract changed"):
        verify_fsl_probtrackx_receipt(
            fixture["receipt"],
            artifact_root=fixture["root"],
            expected_identity=fixture["identity"],
            expected_compartments=COMPARTMENTS,
            expected_random_seed=18,
        )


def _rewrite_producer_receipt(
    fixture,
    output_path,
    *,
    source_state_pre=None,
    probtrackx_argv=None,
):
    write_fsl_probtrackx_receipt(
        output_path,
        artifact_root=fixture["root"],
        identity=fixture["identity"],
        configured_compartments=COMPARTMENTS,
        random_seed=17,
        run_dir=fixture["run_dir"],
        output_seeds_path=fixture["output_seeds"],
        target_list_path=fixture["target_list"],
        map_paths=fixture["maps"],
        seed_path=fixture["seed"],
        avoid_path=fixture["avoid"],
        brain_mask_path=fixture["brain"],
        bedpostx_path=fixture["bedpostx"],
        source_state_pre=(
            fixture["source_state_pre"]
            if source_state_pre is None
            else source_state_pre
        ),
        probtrackx_argv=(
            fixture["probtrackx_argv"]
            if probtrackx_argv is None
            else probtrackx_argv
        ),
        target_map_path=fixture["target_map"],
    )


@pytest.mark.parametrize(
    ("weighting", "mutation"),
    [
        ("unit", "seed"),
        ("unit", "add_pd"),
        ("path_length", "drop_pd"),
        ("unit", "reorder"),
    ],
)
def test_receipt_writer_rejects_noncanonical_executed_argv(
    tmp_path, weighting, mutation
):
    fixture = _producer_fixture(tmp_path, weighting=weighting)
    argv = list(fixture["probtrackx_argv"])
    if mutation == "seed":
        argv[1] = "--rseed=18"
    elif mutation == "add_pd":
        argv.append("--pd")
    elif mutation == "drop_pd":
        argv.remove("--pd")
    else:
        argv[2], argv[3] = argv[3], argv[2]

    with pytest.raises(ValueError, match="canonical weighted command"):
        _rewrite_producer_receipt(
            fixture,
            fixture["result_dir"] / "bad_argv.json",
            probtrackx_argv=argv,
        )


def test_receipt_verifier_rejects_rehashed_noncanonical_argv(tmp_path):
    fixture = _producer_fixture(tmp_path)
    value = json.loads(fixture["receipt"].read_text())
    value["command_contract"]["argv"][1] = "--rseed=18"
    value["receipt_payload_sha256"] = fsl_provenance._pretty_payload_sha256(
        value, "receipt_payload_sha256"
    )
    fixture["receipt"].write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical exact argv"):
        verify_fsl_probtrackx_receipt(
            fixture["receipt"],
            artifact_root=fixture["root"],
            expected_identity=fixture["identity"],
            expected_compartments=COMPARTMENTS,
            expected_random_seed=17,
        )


def test_receipt_writer_rejects_input_mutation_across_producer_boundary(tmp_path):
    fixture = _producer_fixture(tmp_path)
    fixture["seed"].write_text("changed during producer execution", encoding="utf-8")

    with pytest.raises(ValueError, match="causal inputs changed across"):
        _rewrite_producer_receipt(
            fixture,
            fixture["result_dir"] / "mutated_input.json",
        )


def test_raw_receipt_writer_rejects_source_change_after_pre_snapshot(tmp_path):
    fixture = _producer_fixture(tmp_path)
    verified = verify_fsl_probtrackx_receipt(
        fixture["receipt"],
        artifact_root=fixture["root"],
        expected_identity=fixture["identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
    )
    pre_state = capture_fsl_raw_compartment_source_state(
        fixture["receipt"],
        artifact_root=fixture["root"],
        verified_producer=verified,
        compartment="matrix",
    )
    raw = fixture["result_dir"] / "left_matrix_raw.nii.gz"
    candidate, derivation_argv = create_fsl_raw_compartment_candidate(
        raw, [fixture["maps"][0]]
    )
    candidate.write_bytes(fixture["maps"][0].read_bytes())
    fixture["maps"][0].write_text("changed during aggregation", encoding="utf-8")

    with pytest.raises(ValueError, match="hash/size mismatch"):
        write_fsl_raw_compartment_receipt(
            fixture["result_dir"] / "left_matrix_raw_derivation.json",
            artifact_root=fixture["root"],
            identity=_identity(),
            compartment="matrix",
            configured_compartments=COMPARTMENTS,
            random_seed=17,
            producer_receipt_path=fixture["receipt"],
            source_state_pre=pre_state,
            raw_candidate_path=candidate,
            derivation_argv=derivation_argv,
            raw_path=raw,
        )
    candidate.unlink(missing_ok=True)


def _sealed_bundle(tmp_path: Path):
    fixture = _producer_fixture(tmp_path)
    result_dir = fixture["result_dir"]
    raw_paths = [result_dir / f"left_{compartment}_raw.nii.gz" for compartment in COMPARTMENTS]
    ratio_paths = [
        _write(
            result_dir / f"left_{compartment}_ratio.nii.gz",
            f"ratio:{compartment}",
        )
        for compartment in COMPARTMENTS
    ]
    voxel_paths = [
        _write(
            result_dir / f"left_{compartment}_voxels.nii.gz",
            f"voxels:{compartment}",
        )
        for compartment in COMPARTMENTS
    ]
    indexed = _write(result_dir / "left_compartments_indexed_voxels.nii.gz")
    manifest = result_dir / "compartment_voxels_manifest.tsv"
    seal = result_dir / "fsl_compartment_bundle.json"
    base_identity = _identity()
    derivation = build_fsl_compartment_derivation_contract(
        wta_min_ratio=0.05,
        wta_eq_tolerance=1e-12,
        single_map_max_fraction=0.05,
    )
    verified_producer = verify_fsl_probtrackx_receipt(
        fixture["receipt"],
        artifact_root=fixture["root"],
        expected_identity=fixture["identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
    )
    raw_receipts = []
    for compartment, raw_path in zip(COMPARTMENTS, raw_paths, strict=True):
        pre_state = capture_fsl_raw_compartment_source_state(
            fixture["receipt"],
            artifact_root=fixture["root"],
            verified_producer=verified_producer,
            compartment=compartment,
        )
        raw_receipt = result_dir / f"left_{compartment}_raw_derivation.json"
        selected = verified_producer.map_paths_by_compartment[compartment]
        candidate, derivation_argv = create_fsl_raw_compartment_candidate(
            raw_path, selected
        )
        candidate.write_bytes(selected[0].read_bytes())
        write_fsl_raw_compartment_receipt(
            raw_receipt,
            artifact_root=fixture["root"],
            identity=base_identity,
            compartment=compartment,
            configured_compartments=COMPARTMENTS,
            random_seed=17,
            producer_receipt_path=fixture["receipt"],
            source_state_pre=pre_state,
            raw_candidate_path=candidate,
            derivation_argv=derivation_argv,
            raw_path=raw_path,
        )
        raw_receipts.append(raw_receipt)
    write_fsl_compartment_manifest(
        manifest,
        identity=base_identity,
        compartments=COMPARTMENTS,
        raw_paths=raw_paths,
        ratio_paths=ratio_paths,
        voxel_paths=voxel_paths,
        derivation_contract=derivation,
    )
    seal_fsl_compartment_bundle(
        seal,
        artifact_root=fixture["root"],
        identity=base_identity,
        configured_compartments=COMPARTMENTS,
        random_seed=17,
        receipt_paths=[fixture["receipt"]],
        raw_derivation_receipt_paths=raw_receipts,
        raw_paths=raw_paths,
        ratio_paths=ratio_paths,
        voxel_paths=voxel_paths,
        indexed_voxels_path=indexed,
        manifest_path=manifest,
        derivation_contract=derivation,
    )
    return {
        **fixture,
        "base_identity": base_identity,
        "raw_paths": raw_paths,
        "raw_receipts": raw_receipts,
        "ratio_paths": ratio_paths,
        "voxel_paths": voxel_paths,
        "indexed": indexed,
        "manifest": manifest,
        "seal": seal,
        "derivation": derivation,
    }


def test_bundle_seal_binds_receipts_identity_derivation_and_all_outputs(tmp_path):
    fixture = _sealed_bundle(tmp_path)
    value = json.loads(fixture["seal"].read_text())
    assert value["schema_version"] == FSL_COMPARTMENT_BUNDLE_SCHEMA
    assert value["random_seed"] == 17
    assert value["identity"] == fixture["base_identity"]
    assert [row["compartment"] for row in value["artifacts"]["raw_maps"]] == list(
        COMPARTMENTS
    )

    verified = verify_fsl_compartment_bundle(
        fixture["seal"],
        artifact_root=fixture["root"],
        expected_identity=fixture["base_identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
        expected_raw_derivation_receipt_paths=fixture["raw_receipts"],
        expected_raw_paths=fixture["raw_paths"],
        expected_ratio_paths=fixture["ratio_paths"],
        expected_voxel_paths=fixture["voxel_paths"],
        expected_indexed_voxels_path=fixture["indexed"],
        expected_manifest_path=fixture["manifest"],
    )
    assert verified.receipt_paths == (fixture["receipt"].resolve(),)
    assert verified.raw_derivation_receipt_paths == tuple(
        path.resolve() for path in fixture["raw_receipts"]
    )
    assert verified.raw_paths == tuple(path.resolve() for path in fixture["raw_paths"])


def test_raw_derivation_receipt_binds_sources_contract_and_raw_hash(tmp_path):
    fixture = _sealed_bundle(tmp_path)
    value = json.loads(fixture["raw_receipts"][0].read_text())
    assert value["schema_version"] == FSL_RAW_COMPARTMENT_RECEIPT_SCHEMA
    assert value["sources_stable"] is True
    assert value["aggregation_contract"]["operation"] == (
        "copy_exact_receipted_map"
    )
    publication = value["aggregation_contract"]["publication_contract"]
    assert publication["publication_operation"] == "os.replace"
    assert publication["candidate_sha256"] == value["raw_output"]["sha256"]
    assert publication["single_source_digest_match"] is True
    verified = verify_fsl_raw_compartment_receipt(
        fixture["raw_receipts"][0],
        artifact_root=fixture["root"],
        expected_identity=fixture["base_identity"],
        expected_compartment="matrix",
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
        expected_raw_path=fixture["raw_paths"][0],
        expected_producer_receipt_path=fixture["receipt"],
    )
    assert verified.raw_sha256 == value["raw_output"]["sha256"]


def _raw_transaction_fixture(tmp_path: Path):
    fixture = _producer_fixture(tmp_path)
    verified = verify_fsl_probtrackx_receipt(
        fixture["receipt"],
        artifact_root=fixture["root"],
        expected_identity=fixture["identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
    )
    pre_state = capture_fsl_raw_compartment_source_state(
        fixture["receipt"],
        artifact_root=fixture["root"],
        verified_producer=verified,
        compartment="matrix",
    )
    raw = fixture["result_dir"] / "left_matrix_raw.nii.gz"
    receipt = fixture["result_dir"] / "left_matrix_raw_derivation.json"
    selected = verified.map_paths_by_compartment["matrix"]
    candidate, argv = create_fsl_raw_compartment_candidate(raw, selected)
    candidate.write_bytes(selected[0].read_bytes())
    return fixture, pre_state, raw, receipt, candidate, argv


def _write_raw_transaction(fixture, pre_state, raw, receipt, candidate, argv):
    return write_fsl_raw_compartment_receipt(
        receipt,
        artifact_root=fixture["root"],
        identity=_identity(),
        compartment="matrix",
        configured_compartments=COMPARTMENTS,
        random_seed=17,
        producer_receipt_path=fixture["receipt"],
        source_state_pre=pre_state,
        raw_candidate_path=candidate,
        derivation_argv=argv,
        raw_path=raw,
    )


def test_raw_transaction_replaces_arbitrary_preexisting_raw_with_exact_candidate(
    tmp_path,
):
    fixture, pre_state, raw, receipt, candidate, argv = _raw_transaction_fixture(
        tmp_path
    )
    _write(raw, "arbitrary pre-existing raw")

    _write_raw_transaction(fixture, pre_state, raw, receipt, candidate, argv)

    assert raw.read_bytes() == fixture["maps"][0].read_bytes()
    value = json.loads(receipt.read_text())
    assert value["raw_output"]["sha256"] == fsl_provenance.sha256_file(
        fixture["maps"][0]
    )


def test_raw_transaction_cannot_bless_arbitrary_single_source_candidate(tmp_path):
    fixture, pre_state, raw, receipt, candidate, argv = _raw_transaction_fixture(
        tmp_path
    )
    _write(raw, "arbitrary pre-existing raw")
    candidate.write_text("arbitrary candidate", encoding="utf-8")

    with pytest.raises(ValueError, match="not an exact byte copy"):
        _write_raw_transaction(fixture, pre_state, raw, receipt, candidate, argv)
    assert raw.read_text(encoding="utf-8") == "arbitrary pre-existing raw"
    assert not receipt.exists()
    candidate.unlink(missing_ok=True)


@pytest.mark.parametrize("replacement_timing", ["before", "after"])
def test_raw_transaction_rejects_concurrent_candidate_or_published_raw_replacement(
    tmp_path, monkeypatch, replacement_timing
):
    fixture, pre_state, raw, receipt, candidate, argv = _raw_transaction_fixture(
        tmp_path
    )
    real_replace = os.replace

    def adversarial_replace(source, destination):
        if Path(source) == candidate:
            if replacement_timing == "before":
                candidate.write_text("replacement before publication", encoding="utf-8")
                real_replace(source, destination)
            else:
                real_replace(source, destination)
                Path(destination).write_text(
                    "replacement after publication", encoding="utf-8"
                )
            return
        real_replace(source, destination)

    monkeypatch.setattr(fsl_provenance.os, "replace", adversarial_replace)
    with pytest.raises(ValueError, match="hash/size mismatch"):
        _write_raw_transaction(fixture, pre_state, raw, receipt, candidate, argv)
    assert not receipt.exists()


def test_multisource_raw_transaction_binds_exact_ordered_fslmaths_command(tmp_path):
    fixture = _producer_fixture(tmp_path, mode="independent", scope="matrix")
    verified = verify_fsl_probtrackx_receipt(
        fixture["receipt"],
        artifact_root=fixture["root"],
        expected_identity=fixture["identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
    )
    selected = verified.map_paths_by_compartment["matrix"]
    assert len(selected) == 2
    pre_state = capture_fsl_raw_compartment_source_state(
        fixture["receipt"],
        artifact_root=fixture["root"],
        verified_producer=verified,
        compartment="matrix",
    )
    raw = fixture["result_dir"] / "left_matrix_raw.nii.gz"
    receipt = fixture["result_dir"] / "left_matrix_raw_derivation.json"
    candidate, argv = create_fsl_raw_compartment_candidate(raw, selected)
    candidate.write_text("simulated fslmaths aggregate", encoding="utf-8")
    reversed_argv = (
        "fslmaths",
        str(selected[1]),
        "-add",
        str(selected[0]),
        str(candidate),
    )

    with pytest.raises(ValueError, match="command differs from exact source order"):
        write_fsl_raw_compartment_receipt(
            receipt,
            artifact_root=fixture["root"],
            identity=_identity(mode="independent"),
            compartment="matrix",
            configured_compartments=COMPARTMENTS,
            random_seed=17,
            producer_receipt_path=fixture["receipt"],
            source_state_pre=pre_state,
            raw_candidate_path=candidate,
            derivation_argv=reversed_argv,
            raw_path=raw,
        )
    assert not raw.exists()

    write_fsl_raw_compartment_receipt(
        receipt,
        artifact_root=fixture["root"],
        identity=_identity(mode="independent"),
        compartment="matrix",
        configured_compartments=COMPARTMENTS,
        random_seed=17,
        producer_receipt_path=fixture["receipt"],
        source_state_pre=pre_state,
        raw_candidate_path=candidate,
        derivation_argv=argv,
        raw_path=raw,
    )
    contract = json.loads(receipt.read_text())["aggregation_contract"]
    assert contract["derivation_argv"] == [
        "fslmaths",
        pre_state["selected_maps"][0]["path"],
        "-add",
        pre_state["selected_maps"][1]["path"],
        "<private-candidate>",
    ]
    assert contract["publication_contract"]["single_source_digest_match"] is False


@pytest.mark.parametrize("artifact", ["raw_paths", "ratio_paths", "voxel_paths"])
def test_bundle_verifier_rejects_final_map_tamper(tmp_path, artifact):
    fixture = _sealed_bundle(tmp_path)
    fixture[artifact][0].write_text("tampered", encoding="utf-8")

    with pytest.raises(ValueError, match="hash/size mismatch"):
        verify_fsl_compartment_bundle(
            fixture["seal"],
            artifact_root=fixture["root"],
            expected_identity=fixture["base_identity"],
            expected_compartments=COMPARTMENTS,
            expected_random_seed=17,
        )


def test_stale_raw_derivation_receipt_cannot_bless_replaced_raw(tmp_path):
    fixture = _sealed_bundle(tmp_path)
    fixture["raw_paths"][0].write_text("stale replacement", encoding="utf-8")

    with pytest.raises(ValueError, match="hash/size mismatch"):
        seal_fsl_compartment_bundle(
            fixture["result_dir"] / "replayed_bundle.json",
            artifact_root=fixture["root"],
            identity=fixture["base_identity"],
            configured_compartments=COMPARTMENTS,
            random_seed=17,
            receipt_paths=[fixture["receipt"]],
            raw_derivation_receipt_paths=fixture["raw_receipts"],
            raw_paths=fixture["raw_paths"],
            ratio_paths=fixture["ratio_paths"],
            voxel_paths=fixture["voxel_paths"],
            indexed_voxels_path=fixture["indexed"],
            manifest_path=fixture["manifest"],
            derivation_contract=fixture["derivation"],
        )


def test_bundle_verifier_rejects_seed_replay(tmp_path):
    fixture = _sealed_bundle(tmp_path)

    with pytest.raises(ValueError, match="random seed differs"):
        verify_fsl_compartment_bundle(
            fixture["seal"],
            artifact_root=fixture["root"],
            expected_identity=fixture["base_identity"],
            expected_compartments=COMPARTMENTS,
            expected_random_seed=18,
        )


def test_bundle_verifier_rejects_receipt_replay(tmp_path):
    fixture = _sealed_bundle(tmp_path)
    value = json.loads(fixture["seal"].read_text())
    value["upstream_receipts"][0]["scope"] = "matrix"
    # Deliberately cannot repair the integrity hash through the public
    # interface; a replayed scope must fail before any result is accepted.
    value["seal_payload_sha256"] = "0" * 64
    fixture["seal"].write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="payload hash mismatch"):
        verify_fsl_compartment_bundle(
            fixture["seal"],
            artifact_root=fixture["root"],
            expected_identity=fixture["base_identity"],
            expected_compartments=COMPARTMENTS,
            expected_random_seed=17,
        )


def _workflow_block(source: str, kind: str, name: str) -> str:
    marker = f"{kind} {name}:"
    tail = source.split(marker, 1)[1]
    boundaries = [
        position
        for token in ("\nrule ", "\ncheckpoint ")
        if (position := tail.find(token)) >= 0
    ]
    return tail[: min(boundaries)] if boundaries else tail


def _rule_block(source: str, rule_name: str) -> str:
    return _workflow_block(source, "rule", rule_name)


def test_rules_split_weighted_provenance_from_unchanged_legacy_namespaces():
    root = Path(__file__).resolve().parents[3]
    legacy_constraint = 'mode_suffix="(?:_(?:competitive|independent))?"'
    weighted_constraint = (
        'mode_suffix="_(?:competitive|independent)_weight-'
        '(?:unit|path_length)"'
    )
    for target_type in ("st", "ct"):
        source = (
            root
            / f"workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_{target_type}.smk"
        ).read_text()
        legacy_collector = _rule_block(
            source, f"collect_probtrackx_{target_type}_raw_compartment"
        )
        legacy_combiner = _rule_block(
            source, f"combine_probtrackx_{target_type}_compartments"
        )
        weighted_collector = _rule_block(
            source, f"collect_weighted_probtrackx_{target_type}_raw_compartment"
        )
        weighted_combiner = _rule_block(
            source, f"combine_weighted_probtrackx_{target_type}_compartments"
        )
        assert legacy_constraint in legacy_collector
        assert legacy_constraint in legacy_combiner
        assert "verify_fsl_probtrackx_receipt" not in legacy_collector
        assert "seal_fsl_compartment_bundle" not in legacy_combiner
        assert weighted_constraint in weighted_collector
        assert weighted_constraint in weighted_combiner
        assert "verify_fsl_probtrackx_receipt" in weighted_collector
        assert "capture_fsl_raw_compartment_source_state" in weighted_collector
        assert "create_fsl_raw_compartment_candidate" in weighted_collector
        assert "write_fsl_raw_compartment_receipt" in weighted_collector
        assert "raw_candidate_path=candidate" in weighted_collector
        assert "derivation_argv=derivation_argv" in weighted_collector
        assert "raw_derivation.json" in weighted_collector
        assert "verify_fsl_raw_compartment_receipt" in weighted_combiner
        assert "raw_receipts=" in weighted_combiner
        assert "seal_fsl_compartment_bundle" in weighted_combiner
        assert "fsl_compartment_bundle.json" in weighted_combiner

        assert source.count("{params.probtrackx_bin} --rseed={params.r_seed}") == 2
        assert source.count("{params.weighting_flag} \\") == 2
        assert source.count('find "{params.output_dir}" -type f') == 2
        # Both compute backends are config-selected, never hardcoded in a rule.
        assert "probtrackx2_gpu" not in source
        assert "bedpostx_gpu" not in source


def test_weighted_checkpoints_own_receipts_and_cannot_posthoc_restamp_maps():
    root = Path(__file__).resolve().parents[3]
    cases = {
        "st": (
            "run_weighted_single_target_prob_tractography_fsl_competitive",
            "run_weighted_single_target_prob_tractography_fsl_independent",
        ),
        "ct": (
            "run_weighted_composite_target_prob_tractography_fsl_competitive",
            "run_weighted_composite_target_prob_tractography_fsl_independent",
        ),
    }
    for target_type, checkpoint_names in cases.items():
        source = (
            root
            / f"workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_{target_type}.smk"
        ).read_text()
        assert f"rule record_weighted_probtrackx_{target_type}" not in source
        for checkpoint_name in checkpoint_names:
            block = _workflow_block(source, "checkpoint", checkpoint_name)
            assert "receipt=" in block
            assert "_run_weighted_fsl_" in block
            assert 'mode_suffix="_' in block
            assert "_weight-(?:unit|path_length)" in block
            assert "container: config['singularity'].get('fsl')" in block

        helper = source.split(
            f"def _run_weighted_fsl_{target_type}_producer", 1
        )[1].split("\n\nrule ", 1)[0]
        assert helper.index("build_fsl_probtrackx_argv(") < helper.index(
            "capture_fsl_probtrackx_input_state("
        )
        assert helper.index("capture_fsl_probtrackx_input_state(") < helper.index(
            "shell(command)"
        )
        assert helper.index("shell(command)") < helper.index(
            "write_fsl_probtrackx_receipt("
        )
        assert "source_state_pre=source_state_pre" in helper
        assert "probtrackx_argv=probtrackx_argv" in helper
        assert "receipt_path.unlink(missing_ok=True)" in helper


def test_weighted_target_parcellation_routes_to_receipting_checkpoint():
    root = Path(__file__).resolve().parents[3]
    source = (
        root
        / "workflow/rules_singularity/p_tractography/target_parcellation.smk"
    ).read_text()
    helper = source.split("def _fsl_target_parcellation_raw_maps", 1)[1].split(
        "\n\ndef ", 1
    )[0]
    assert (
        "checkpoints.run_weighted_single_target_prob_tractography_fsl_competitive"
        in helper
    )
    assert "get_connectivity_weighting_for_wildcards(wc) is not None" in helper
    assert "resolve_probtrackx_map_inventory(" in helper
    assert "get_st_target_file_competitive(wc)" in helper
    assert "os.path.dirname(output_manifest)" in helper
    assert "source_target_id'] in name" not in helper


def _argv_fixture(tmp_path, **kwargs):
    root = tmp_path / "sub-01"
    run_dir = root / "fsl_tract" / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    bedpostx = root / "bedpostx_gpu"
    bedpostx.mkdir(parents=True, exist_ok=True)
    targets = [_write(root / "masks" / f"t{index}.nii.gz") for index in (1, 2)]
    target_list = _write(
        root / "targets.txt", "".join(f"{path}\n" for path in targets)
    )
    return build_fsl_probtrackx_argv(
        artifact_root=root,
        random_seed=17,
        weighting="unit",
        run_dir=run_dir,
        target_list_path=target_list,
        seed_path=_write(root / "masks" / "seed.nii.gz"),
        avoid_path=_write(root / "masks" / "avoid.nii.gz"),
        brain_mask_path=_write(root / "masks" / "brain.nii.gz"),
        bedpostx_path=bedpostx,
        **kwargs,
    )


def test_probtrackx_argv_defaults_to_the_gpu_executable(tmp_path):
    """Omitting the executable must preserve the frozen legacy command."""
    argv = _argv_fixture(tmp_path)
    assert argv[0] == "probtrackx2_gpu"


def test_probtrackx_argv_accepts_the_cpu_executable(tmp_path):
    """CPU selection may change only argv[0]; every other token is identical."""
    gpu_argv = _argv_fixture(tmp_path, executable="probtrackx2_gpu")
    cpu_argv = _argv_fixture(tmp_path, executable="probtrackx2")

    assert cpu_argv[0] == "probtrackx2"
    assert gpu_argv[0] == "probtrackx2_gpu"
    assert cpu_argv[1:] == gpu_argv[1:]


def test_probtrackx_argv_rejects_an_unapproved_executable(tmp_path):
    """The recorded binary is provenance; arbitrary values must not be accepted."""
    with pytest.raises(ValueError, match="probtrackx executable"):
        _argv_fixture(tmp_path, executable="probtrackx2_evil; rm -rf /")


def _functions_source() -> str:
    root = Path(__file__).resolve().parents[3]
    return (root / "workflow/rules_singularity/functions.smk").read_text()


def test_probtrackx_compute_defaults_to_cpu_in_the_workflow():
    """An absent probtrackx_compute must select the portable CPU command."""
    source = _functions_source()
    block = source.split("def get_probtrackx_compute", 1)[1].split("\n\ndef ", 1)[0]
    assert 'config.get("probtrackx_compute", "cpu")' in block
    assert '{"gpu", "cpu"}' in block


def test_probtrackx_gpu_slots_are_released_on_the_cpu_backend():
    """A CPU run must not reserve a scheduler GPU slot."""
    source = _functions_source()
    block = source.split("def get_probtrackx_gpu_slots", 1)[1].split("\n\ndef ", 1)[0]
    assert 'get_probtrackx_compute() == "gpu"' in block
    assert "return 1 if" in block


def test_bedpostx_backend_selection_rejects_an_ambiguous_stage_pair():
    """Enabling both BedpostX stages leaves tractography input undefined."""
    source = _functions_source()
    block = source.split("def get_bedpostx_stage_name", 1)[1].split("\n\ndef ", 1)[0]
    assert "cpu_enabled and gpu_enabled" in block
    assert "raise ValueError" in block
    assert "reuse_hcp_bedpostx()" in block
    assert '"bedpostx_gpu" if gpu_enabled else "bedpostx_cpu"' in block


def test_fsl_tractography_rules_consume_the_selected_bedpostx_backend():
    """Every FSL consumer must resolve BedpostX, not hardcode the GPU tree."""
    root = Path(__file__).resolve().parents[3]
    consumers = [
        "workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_st.smk",
        "workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_ct.smk",
        "workflow/rules_singularity/p_tractography/quant/reverse_tract.smk",
    ]
    for relative in consumers:
        source = (root / relative).read_text()
        assert "get_bedpostx_folder" in source
        assert "bedpostx_gpu" not in source
        assert "probtrackx2_gpu" not in source


def test_execution_scope_reports_the_selected_bedpostx_backend():
    """QC and partial execution must inventory the model actually produced."""
    root = Path(__file__).resolve().parents[3]
    source = (root / "workflow/NeuroSnake.smk").read_text()
    catalog_block = source.split("fsl_model = []", 1)[1].split(
        '_add_role_targets(catalog, "fsl_tractography_model"', 1
    )[0]
    metadata_block = source.split("fsl_model_producers = []", 1)[1].split(
        'add(\n        "fsl_tractography_model"', 1
    )[0]

    assert "get_bedpostx_stage_name()" in catalog_block
    assert 'f"{{output_path}}/{{subject}}/{bedpostx_stage}"' in catalog_block
    assert "get_bedpostx_stage_name()" in metadata_block
    assert 'bedpostx_stage == "bedpostx_cpu"' in metadata_block
    assert 'fsl_model_producers.append("bedpostx_cpu_fsl")' in metadata_block


def test_weighted_producers_record_the_selected_executable():
    """The receipt argv must carry the binary that actually ran."""
    root = Path(__file__).resolve().parents[3]
    for target_type in ("st", "ct"):
        source = (
            root
            / f"workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_{target_type}.smk"
        ).read_text()
        helper = source.split(
            f"def _run_weighted_fsl_{target_type}_producer", 1
        )[1].split("\n\nrule ", 1)[0]
        assert "executable=get_probtrackx_executable()" in helper


def test_probtrackx_cpu_backend_reuses_the_shipped_cpu_resource_block():
    """CPU tracking needs its own wall time, not the GPU block's 720 minutes."""
    source = _functions_source()
    block = source.split("def get_probtrackx_resource_key", 1)[1].split(
        "\n\ndef ", 1
    )[0]
    assert '"probtrackx2_cpu"' in block
    assert '"probtrackx2_gpu"' in block

    root = Path(__file__).resolve().parents[3]
    resources = (root / "workflow/configs/resources.yaml").read_text()
    assert "probtrackx2_cpu:" in resources
    assert "probtrackx2_gpu:" in resources


def test_receipt_accepts_a_cpu_backend_run_end_to_end(tmp_path):
    """A CPU run must be certifiable.

    Regression: the writer re-derived the canonical argv without the
    executable, so it always expected probtrackx2_gpu and refused to certify a
    real probtrackx2 run with "Executed ProbtrackX argv differs from the
    canonical weighted command". Only a real execution caught this — the dry
    run never runs the weighted producer.
    """
    fixture = _producer_fixture(tmp_path)
    cpu_argv = ("probtrackx2",) + tuple(fixture["probtrackx_argv"][1:])
    receipt = fixture["result_dir"] / "cpu_receipt.json"

    write_fsl_probtrackx_receipt(
        receipt,
        artifact_root=fixture["root"],
        identity=fixture["identity"],
        configured_compartments=COMPARTMENTS,
        random_seed=17,
        run_dir=fixture["run_dir"],
        output_seeds_path=fixture["output_seeds"],
        target_list_path=fixture["target_list"],
        map_paths=fixture["maps"],
        seed_path=fixture["seed"],
        avoid_path=fixture["avoid"],
        brain_mask_path=fixture["brain"],
        bedpostx_path=fixture["bedpostx"],
        source_state_pre=fixture["source_state_pre"],
        probtrackx_argv=cpu_argv,
        target_map_path=fixture["target_map"],
    )

    assert json.loads(receipt.read_text())["command_contract"]["argv"][0] == "probtrackx2"
    verify_fsl_probtrackx_receipt(
        receipt,
        artifact_root=fixture["root"],
        expected_identity=fixture["identity"],
        expected_compartments=COMPARTMENTS,
        expected_random_seed=17,
    )


def test_receipt_still_rejects_an_unapproved_executable(tmp_path):
    """Relaxing argv[0] must not become a hole for an arbitrary binary."""
    fixture = _producer_fixture(tmp_path)
    tampered = ("curl",) + tuple(fixture["probtrackx_argv"][1:])

    with pytest.raises(ValueError, match="probtrackx executable"):
        write_fsl_probtrackx_receipt(
            fixture["result_dir"] / "bad_receipt.json",
            artifact_root=fixture["root"],
            identity=fixture["identity"],
            configured_compartments=COMPARTMENTS,
            random_seed=17,
            run_dir=fixture["run_dir"],
            output_seeds_path=fixture["output_seeds"],
            target_list_path=fixture["target_list"],
            map_paths=fixture["maps"],
            seed_path=fixture["seed"],
            avoid_path=fixture["avoid"],
            brain_mask_path=fixture["brain"],
            bedpostx_path=fixture["bedpostx"],
            source_state_pre=fixture["source_state_pre"],
            probtrackx_argv=tampered,
            target_map_path=fixture["target_map"],
        )
