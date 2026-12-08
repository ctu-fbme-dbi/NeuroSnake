"""Per-stage visual QC evidence, report assembly, failure finalisation and rebuild."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import qc_fixture as fx  # noqa: E402
from neurosnake.qc_runlog import parse_snakemake_log, stage_for_rule  # noqa: E402
from neurosnake.stage_qc import (  # noqa: E402
    STAGE_ORDER,
    build_stage_evidence,
    enforce_stop_on_fail,
    load_stage_evidence,
)
from neurosnake.subject_qc import (  # noqa: E402
    finalize_subject_reports,
    load_qc_plan,
    write_qc_plan,
)

LOG = """Building DAG of jobs...
Job stats:
job              count
-------------  -------
all                  1
denoise_mri3         2
tckgen_x             2
total                5

[Sat Nov  7 15:15:47 2026]
rule denoise_mri3:
    output: out/sub-01/denoising/AP_denoised.mif
    jobid: 3
    wildcards: output_path=/x/out, subject=sub-01
[Sat Nov  7 15:16:47 2026]
Finished jobid: 3 (Rule: denoise_mri3)
[Sat Nov  7 15:16:48 2026]
rule denoise_mri3:
    jobid: 4
    wildcards: output_path=/x/out, subject=sub-02
[Sat Nov  7 15:17:48 2026]
Finished jobid: 4 (Rule: denoise_mri3)
[Sat Nov  7 15:17:50 2026]
rule tckgen_x:
    jobid: 5
    wildcards: subject=sub-01, hemisphere=left
ValueError: P3 TCK command history does not equal the exact argv.
[Sat Nov  7 15:20:00 2026]
Error in rule tckgen_x:
    message: None
    jobid: 5
Exiting because a job execution failed. Look below for error messages
"""


@pytest.fixture()
def subject(tmp_path):
    root = tmp_path / "out/sub-01"
    info = fx.build_subject(root)
    plan = fx.full_plan(root, info["roles"])
    plan["input_manifest"] = {
        "provider": "custom",
        "shell_classification": "multi_shell",
        "artifacts": {"dwi.AP": {"path": "/clinical/PATIENT-XYZ/AP.nii.gz"}},
        "metadata": {"nonzero_shells": [1000, 2000]},
    }
    tsv = write_shell_table(root)
    plan["stage_inputs"]["dwi_shell_summary"] = [str(tsv)]
    write_qc_plan(plan)
    return root, plan


SHELL_TABLE = "b_value\tvolumes\n0\t3\n1000\t3\n2000\t3\n"


def write_shell_table(root: Path, text: str = SHELL_TABLE) -> Path:
    path = root / "dwi_summary/shells.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_every_stage_produces_figures_and_values(subject):
    root, plan = subject
    for stage in STAGE_ORDER:
        record = build_stage_evidence(stage, subject_root=root, plan=plan)
        assert record["status"] == "PASS", (stage, record["checks"], record["presentation_errors"])
        # dwi_shell_summary is a values-only stage: its shell table is the evidence.
        assert record["figures"] or stage == "dwi_shell_summary", stage
        for figure in record["figures"]:
            assert (root / "qc/subject-report" / figure["path"]).is_file()
        assert (root / f"qc/stages/{stage}.json").is_file()
    evidence = load_stage_evidence(root)
    assert set(evidence) == set(STAGE_ORDER)
    values = {v["label"]: v["value"] for v in evidence["tensor_fit"]["values"]}
    assert values["FA agreement FSL vs MRtrix: Pearson r"] > 0.9
    wta = {v["label"]: v["value"] for v in evidence["wta_segmentation"]["values"]}
    assert wta["ct_left_fs_competitive_weight-unit: Dice FSL vs MRtrix (whole_striatum)"] == 1.0


def test_missing_stage_products_fail_only_that_stage(subject):
    root, plan = subject
    shutil.rmtree(root / "dti")
    record = build_stage_evidence("tensor_fit", subject_root=root, plan=plan)
    assert record["status"] == "FAIL"


def test_finalize_merges_evidence_and_run_record(subject, tmp_path):
    root, plan = subject
    attempt = tmp_path / "out/.neurosnake/attempts/20261107T000000Z-a"
    attempt.mkdir(parents=True)
    (attempt / "snakemake.log").write_text(LOG)
    (attempt / "attempt.json").write_text(
        json.dumps({"attempt_id": attempt.name, "status": "failed", "exit_code": 1, "git_commit": "abc"})
    )
    written = finalize_subject_reports(
        output_root=tmp_path / "out",
        attempt_dir=attempt,
        workflow_failure="Snakemake exited with status 1 before mandatory QC completed.",
    )
    assert written == [root / "qc/subject-report/report.json"]
    report = json.loads(written[0].read_text())
    sections = {item["id"]: item for item in report["sections"]}
    for section in ("denoise_gibbs", "registered_masks", "tensor_fit", "wta_segmentation", "bias_correction"):
        assert sections[section]["figures"], section
    assert report["overall_status"] == "FAIL"  # the workflow failure is authoritative
    run = report["run"]
    assert run["attempt"]["git_commit"] == "abc"
    assert run["log"]["first_failure"] == {"rule": "tckgen_x", "stage": "tractography"}
    rules = {item["rule"]: item for item in run["log"]["rules"]}
    assert rules["denoise_mri3"]["finished"] == 1  # filtered to sub-01
    assert rules["denoise_mri3"]["seconds"] == 60.0
    overview = {row["section"]: row for row in report["overview"]}
    assert overview["denoise_gibbs"]["ran"].startswith("done")
    html = (root / "qc/subject-report/index.html").read_text()
    assert "Run: aimed vs executed" in html and "<img" in html
    assert "PATIENT-XYZ" not in html and "/clinical/" not in html
    cohort = (tmp_path / "out/qc/index.html").read_text()
    assert "sub-01/qc/subject-report/index.html" in cohort


def test_finalize_computes_missing_evidence_for_finished_stages(subject, tmp_path):
    root, _plan = subject
    for record in (root / "qc/stages").glob("*.json"):
        record.unlink()
    finalize_subject_reports(output_root=tmp_path / "out")
    evidence = load_stage_evidence(root)
    assert "denoise_gibbs" in evidence and "registration" in evidence


def test_failure_without_plan_marks_stages_not_run(tmp_path):
    root = tmp_path / "out/sub-02"
    root.mkdir(parents=True)
    manifest = {
        "provider": "custom",
        "shell_classification": "single_shell",
        "artifacts": {"dwi.AP": {"path": "/x/AP.nii.gz"}},
        "metadata": {},
    }
    config = {"output_path": str(tmp_path / "out"), "enabled_stages": [], "input_data": {}}
    (root / "qc/subject-report").mkdir(parents=True)
    (root / "qc/subject-report/report.json").write_text("{\"stale\": true}")
    finalize_subject_reports(
        output_root=tmp_path / "out",
        workflow_failure="boom",
        fallback_config=config,
        fallback_manifests={"sub-02": manifest},
    )
    report = json.loads((root / "qc/subject-report/report.json").read_text())
    assert report.get("stale") is None  # stale report replaced
    statuses = {item["id"]: item["status"] for item in report["sections"]}
    assert statuses["tractography"] == "NOT_RUN"
    assert report["overall_status"] == "FAIL"


def test_rebuild_discovers_plan_for_old_outputs(subject, tmp_path):
    root, _ = subject
    (root / "qc/subject-report/plan.json").unlink()
    written = finalize_subject_reports(
        output_root=tmp_path / "out",
        fallback_config={"output_path": str(tmp_path / "out"), "pipeline_settings": {"compartments": ["whole_striatum"]}},
        discover=True,
    )
    assert written
    plan = load_qc_plan(root)
    assert plan["source"] == "discovered"
    assert "wta_segmentation" in plan["stages"]


def _spy_fig_ortho(monkeypatch):
    from neurosnake import qc_render as qr

    seen = []
    original = qr.fig_ortho

    def spy(output, background, overlays=(), **kwargs):
        seen.append((kwargs.get("title"), list(overlays)))
        return original(output, background, overlays, **kwargs)

    monkeypatch.setattr(qr, "fig_ortho", spy)
    return seen


def test_target_label_map_gets_one_panel_per_engine_and_hemisphere(subject, monkeypatch):
    from neurosnake import qc_render as qr

    root, plan = subject
    fx.add_target_parcellation(root)
    seen = _spy_fig_ortho(monkeypatch)
    record = build_stage_evidence("wta_segmentation", subject_root=root, plan=plan)

    assert record["status"] == "PASS"
    captions = [item["caption"] for item in record["figures"] if "target-level" in item["caption"]]
    assert len(captions) == 4
    assert all(item["path"].endswith(".png") for item in record["figures"])
    for title in ("FSL left target labels", "MRtrix right target labels"):
        overlays = next(entries for name, entries in seen if name == title)
        entries = qr.legend_entries(overlays)
        assert [name for name, _ in entries] == fx.TARGET_NAMES
        assert len({colour for _, colour in entries}) == len(fx.TARGET_NAMES)


def test_registered_mask_legend_has_nine_distinct_colours(subject, monkeypatch):
    from neurosnake import qc_render as qr

    root, plan = subject
    targets = []
    for name in fx.TARGET_NAMES:
        mask = np.zeros(fx.SHAPE)
        mask[6:10, 17:21, 9:13] = 1
        targets.append(str(fx.nii(root / f"masks_dwi/target_left/{name}/{name}_from_mni_in_DWI_fs_thr.nii.gz", mask)))
    plan["roles"]["registered_target_masks"] = targets
    seen = _spy_fig_ortho(monkeypatch)
    record = build_stage_evidence("registered_masks", subject_root=root, plan=plan)

    assert record["status"] == "PASS"
    overlays = next(entries for name, entries in seen if name == "FS left masks")
    entries = qr.legend_entries(overlays)
    assert len(entries) == 9
    assert len({colour for _, colour in entries}) == 9


def test_path_projections_state_colour_scale_and_unit(subject):
    root, plan = subject
    record = build_stage_evidence("tractography", subject_root=root, plan=plan)
    captions = [item["caption"] for item in record["figures"] if "maximum-intensity" in item["caption"]]
    assert captions
    for caption in captions:
        assert "log colour scale" in caption and "1st–99.5th" in caption


def test_rebuild_without_configuration_reads_phases_from_files(tmp_path):
    root = tmp_path / "out/sub-01"
    info = fx.build_subject(root, phases=(("LR", 1), ("RL", -1)))
    plan = fx.full_plan(root, info["roles"], config={"output_path": str(tmp_path / "out")})
    write_qc_plan(plan)
    finalize_subject_reports(output_root=tmp_path / "out", fallback_config={"output_path": str(tmp_path / "out")})

    report = json.loads((root / "qc/subject-report/report.json").read_text())
    assert report["configuration_recorded"] is False
    assert report["overall_status"] != "FAIL"
    denoise = next(item for item in report["sections"] if item["id"] == "denoise_gibbs")
    assert denoise["status"] == "PASS"
    assert all(check["status"] != "FAIL" for check in denoise["checks"])
    assert denoise["figures"] and all("LR" in item["caption"] or "RL" in item["caption"] for item in denoise["figures"])
    assert load_stage_evidence(root)["denoise_gibbs"]["status"] == "PASS"
    assert "Rebuilt without run configuration" in (root / "qc/subject-report/index.html").read_text()


def test_healthy_configured_subject_has_no_failed_check(subject, tmp_path):
    root, _plan = subject
    fx.add_target_parcellation(root)
    finalize_subject_reports(output_root=tmp_path / "out")

    report = json.loads((root / "qc/subject-report/report.json").read_text())
    failed = [
        check["id"]
        for section in report["sections"]
        for check in section["checks"]
        if check["status"] == "FAIL"
    ]
    assert failed == []
    assert report["overall_status"] != "FAIL"
    assert report["configuration_recorded"] is True
    assert "Rebuilt without run configuration" not in (root / "qc/subject-report/index.html").read_text()


def test_stop_on_stage_fail_is_opt_in():
    record = {"stage": "tensor_fit", "status": "FAIL", "checks": [{"status": "FAIL", "summary": "x"}]}
    enforce_stop_on_fail(record, {"quality_control": {}})
    with pytest.raises(RuntimeError):
        enforce_stop_on_fail(record, {"quality_control": {"stop_on_stage_fail": True}})


def test_runlog_stage_mapping_and_nothing_to_do():
    assert stage_for_rule("denoise_mri3") == "denoise_gibbs"
    assert stage_for_rule("tckgen_composite_mrtrix_ct_competitive_weighted") == "tractography"
    assert stage_for_rule("combine_weighted_probtrackx_ct_compartments") == "wta_segmentation"
    assert stage_for_rule("tensor_fit_fsl") == "tensor_fit"
    record = parse_snakemake_log("Building DAG of jobs...\nNothing to be done (all requested files are present and up to date).\n")
    assert record["nothing_to_do"] is True
    assert record["rules"] == []


def test_dwi_shell_summary_shows_the_shell_table_and_fails_without_it(subject):
    root, plan = subject
    record = build_stage_evidence("dwi_shell_summary", subject_root=root, plan=plan)
    assert record["status"] == "PASS"
    values = {v["label"]: v["value"] for v in record["values"]}
    assert values == {"b = 0 s/mm²": 3, "b = 1000 s/mm²": 3, "b = 2000 s/mm²": 3, "Diffusion shells": 2}
    assert [c["status"] for c in record["checks"]] == ["PASS"]

    write_shell_table(root, "b_value\tvolumes\n")
    assert build_stage_evidence("dwi_shell_summary", subject_root=root, plan=plan)["status"] == "FAIL"

    (root / "dwi_summary/shells.tsv").unlink()
    record = build_stage_evidence("dwi_shell_summary", subject_root=root, plan=plan)
    assert record["status"] == "FAIL"
    assert record["checks"][0]["id"] == "dwi_shell_summary.shells"


def test_runlog_maps_shell_summary_rule_to_its_stage():
    assert stage_for_rule("dwi_shell_summary") == "dwi_shell_summary"


def test_cli_rebuild_qc(subject, tmp_path, capsys):
    from neurosnake.cli import main

    root, _ = subject
    shutil.rmtree(root / "qc/stages")
    code = main(["report", "--output-path", str(tmp_path / "out"), "--rebuild-qc", "--subject", "sub-01"])
    assert code == 0
    assert (root / "qc/subject-report/index.html").is_file()
    assert (tmp_path / "out/qc/index.html").is_file()
    assert "Rebuilt 1 subject QC report" in capsys.readouterr().out


def test_cli_rebuild_reads_the_configuration_recorded_with_the_attempt(subject, tmp_path):
    from neurosnake.cli import main

    root, _ = subject
    attempt = tmp_path / "out/.neurosnake/attempts/20261107T000000Z-a"
    attempt.mkdir(parents=True)
    (attempt / "attempt.json").write_text(
        json.dumps(
            {
                "attempt_id": attempt.name,
                "status": "succeeded",
                "exit_code": 0,
                "output_path": str(tmp_path / "out"),
                "started_at": "2026-11-07T00:00:00+00:00",
                "finished_at": "2026-11-07T00:01:00+00:00",
            }
        )
    )
    (attempt / "effective-config.yaml").write_text(
        "output_path: " + str(tmp_path / "out") + "\npipeline_settings:\n  compartments: [whole_striatum]\n"
    )
    (root / "qc/subject-report/plan.json").unlink()
    main(["report", "--output-path", str(tmp_path / "out"), "--rebuild-qc", "--subject", "sub-01"])

    report = json.loads((root / "qc/subject-report/report.json").read_text())
    assert report["configuration_recorded"] is True
    assert report["configuration"]["compartments"] == ["whole_striatum"]


def test_qc_stage_rule_inventory_matches_stage_registry():
    text = (ROOT / "workflow/rules_singularity/validation/subject_qc.smk").read_text()
    assert "rule qc_stage:" in text and "rule qc_tdi_mrtrix:" in text
    assert "onstart:" in text


def test_report_files_honour_umask_not_mkstemp_0600(tmp_path):
    import os
    import stat

    from neurosnake.subject_qc import _atomic_text

    previous = os.umask(0o007)
    try:
        path = _atomic_text(tmp_path / "x.html", "x")
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o660


def test_label_map_panels_do_not_hide_missing_wta_products(subject):
    root, plan = subject
    fx.add_target_parcellation(root)
    for path in [
        *root.glob("fsl_tract/*_results/*_compartments_indexed_voxels.nii.gz"),
        *root.glob("mrtrix_tract_*/*_results/*_compartments_indexed_voxels.mif"),
    ]:
        path.unlink()
    record = build_stage_evidence("wta_segmentation", subject_root=root, plan=plan)

    assert record["figures"]
    products = [check for check in record["checks"] if check["id"] == "wta_segmentation.products"]
    assert products and products[0]["status"] == "NOT_RUN"


def _attempt_with_config(out: Path, text: str) -> None:
    attempt = out / ".neurosnake/attempts/20261107T000000Z-a"
    attempt.mkdir(parents=True)
    record = {
        "attempt_id": attempt.name,
        "status": "succeeded",
        "exit_code": 0,
        "output_path": str(out),
        "started_at": "2026-11-07T00:00:00+00:00",
        "finished_at": "2026-11-07T00:01:00+00:00",
    }
    (attempt / "attempt.json").write_text(json.dumps(record))
    (attempt / "effective-config.yaml").write_text(f"output_path: {out}\n{text}")


@pytest.mark.parametrize(
    ("source", "key", "expected"),
    [
        ("attempt", "compartments", ["attempt_only"]),  # beats the plan's whole_striatum
        ("plan.json", "compartments", ["whole_striatum"]),
        ("--config", "hemispheres", ["left"]),  # beats the plan's left and right
    ],
)
def test_cli_rebuild_names_the_configuration_source_and_applies_it(subject, tmp_path, capsys, source, key, expected):
    from neurosnake.cli import main
    import yaml

    root, _ = subject
    out = tmp_path / "out"
    args = ["report", "--output-path", str(out), "--rebuild-qc", "--subject", "sub-01"]
    if source == "attempt":
        _attempt_with_config(out, "pipeline_settings:\n  compartments: [attempt_only]\n")
    if source == "--config":
        explicit_config = yaml.safe_load((ROOT / "workflow/configs/config.yaml").read_text(encoding="utf-8"))
        explicit_config["output_path"] = str(out)
        explicit_config["pipeline_settings"]["hemispheres"] = ["left"]
        explicit = tmp_path / "explicit.yaml"
        explicit.write_text(yaml.safe_dump(explicit_config), encoding="utf-8")
        args = ["report", "--config", str(explicit), "--rebuild-qc", "--subject", "sub-01"]
    main(args)

    assert f"report: configuration from {source}" in capsys.readouterr().out
    report = json.loads((root / "qc/subject-report/report.json").read_text())
    assert report["configuration_recorded"] is True
    assert report["configuration"][key] == expected


def test_cli_rebuild_without_any_configuration_says_none(subject, tmp_path, capsys):
    from neurosnake.cli import main

    root, _ = subject
    (root / "qc/subject-report/plan.json").unlink()
    main(["report", "--output-path", str(tmp_path / "out"), "--rebuild-qc", "--subject", "sub-01"])

    assert "report: configuration from none" in capsys.readouterr().out
    report = json.loads((root / "qc/subject-report/report.json").read_text())
    assert report["configuration_recorded"] is False
    assert report["overall_status"] != "FAIL"
    assert "Rebuilt without run configuration" in (root / "qc/subject-report/index.html").read_text()
