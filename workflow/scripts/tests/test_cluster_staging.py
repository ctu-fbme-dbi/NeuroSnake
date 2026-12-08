"""Staging plan, config rewrite, copy and CLI for ``neurosnake.cluster_staging``."""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "workflow/lib"))

from neurosnake import cluster_staging as cs  # noqa: E402
from neurosnake.cluster_staging import StagingError, build_plan, stage  # noqa: E402


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def trees(tmp_path):
    persist = tmp_path / "persist"
    checkout = persist / "NeuroSnake"
    _write(checkout / "workflow/scripts/export_vars.sh", "#!/bin/bash\n")
    input_dir = persist / "input"
    _write(input_dir / "sub-01/dwi.nii.gz", "dwi1")
    _write(input_dir / "sub-02/dwi.nii.gz", "dwi2")
    masks = persist / "masks"
    _write(masks / "seed.nii.gz", "seed")
    _write(masks / "avoid/ventricle.nii.gz", "avoid")
    templates = persist / "templates"
    _write(templates / "MNI.nii.gz", "mni")
    licence = _write(persist / "licence.txt", "licence")
    sif_fsl = _write(persist / "images/fsl.sif", "fsl")
    sif_mrtrix = _write(persist / "images/mrtrix.sif", "mrtrix")
    return {
        "scratch": tmp_path / "scratch",
        "checkout": checkout,
        "input": input_dir,
        "output": persist / "out",
        "masks": masks,
        "templates": templates,
        "licence": licence,
        "sif_fsl": sif_fsl,
        "sif_mrtrix": sif_mrtrix,
        "persist": persist,
    }


def _config(t) -> dict:
    return {
        "input_path": str(t["input"]),
        "output_path": str(t["output"]),
        "multishell": True,
        "singularity": {
            "enabled": True,
            "fsl": str(t["sif_fsl"]),
            "mrtrix": str(t["sif_mrtrix"]),
            "env_file": "workflow/scripts/export_vars.sh",
            "remote": "docker://example/image:1",
        },
        "masks": {
            "path": str(t["masks"]),
            "exclusion_mask_dir": {"path": str(t["masks"] / "avoid")},
        },
        "templates": str(t["templates"]),
        "freesurfer": {"licence": str(t["licence"])},
        "tools": {"script": str(t["checkout"] / "workflow/scripts/export_vars.sh")},
        "runtime": {"mode": "local"},
        "pipeline_settings": {"subjects": ["sub-01"], "compartments": ["striosome", "matrix"]},
    }


def _roots_by_key(plan):
    return {r.key: r for r in plan.roots}


def _snapshot(base: Path, exclude: Path):
    found = []
    for dirpath, dirnames, filenames in os.walk(base):
        current = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not _excluded(current / d, exclude)]
        found.extend(str(current / name) for name in dirnames + filenames)
    return sorted(found)


def _excluded(path: Path, exclude: Path) -> bool:
    return path == exclude or exclude in path.parents


def test_checkout_and_io_values_rewritten(trees):
    cfg = _config(trees)
    plan = build_plan(cfg, ["sub-01", "sub-02"], trees["scratch"], trees["checkout"])
    scratch = trees["scratch"]
    assert cfg["input_path"] == str(trees["input"])
    assert plan.config["input_path"] == str(scratch / "Data/input")
    assert plan.config["output_path"] == str(scratch / "Data/output")
    assert plan.output_destination == str(trees["output"])
    assert plan.config["tools"]["script"] == str(scratch / "NeuroSnake/workflow/scripts/export_vars.sh")
    roots = _roots_by_key(plan)
    assert roots["checkout"].kind == "checkout"
    assert roots["checkout"].destination == str(scratch / "NeuroSnake")
    assert roots["input_path"].kind == "input"
    assert roots["output_path"].kind == "output"
    assert roots["output_path"].destination == str(scratch / "Data/output")


def test_output_need_not_exist_and_subjects_must(trees):
    cfg = _config(trees)
    assert not trees["output"].exists()
    build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    with pytest.raises(StagingError, match="sub-03, sub-04"):
        build_plan(cfg, ["sub-01", "sub-03", "sub-04"], trees["scratch"], trees["checkout"])


@pytest.mark.parametrize("bad", ["../sub-01", "a/b", "", ".", "sub-01 sub-01"])
def test_subject_names_must_be_single_components(trees, bad):
    with pytest.raises(StagingError):
        build_plan(_config(trees), [bad], trees["scratch"], trees["checkout"])


def test_directory_and_file_roots(trees):
    cfg = _config(trees)
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    roots = _roots_by_key(plan)
    scratch = trees["scratch"]
    assert roots["masks.path"].kind == "directory"
    assert roots["masks.path"].destination == str(scratch / "Data/masks")
    assert roots["templates"].kind == "directory"
    assert roots["templates"].destination == str(scratch / "Data/templates")
    assert roots["freesurfer.licence"].kind == "file"
    assert roots["freesurfer.licence"].destination == str(scratch / "Data/licence.txt")
    assert plan.config["templates"] == str(scratch / "Data/templates")
    assert plan.config["freesurfer"]["licence"] == str(scratch / "Data/licence.txt")


def test_nested_roots_collapse_to_outer(trees):
    plan = build_plan(_config(trees), ["sub-01"], trees["scratch"], trees["checkout"])
    roots = _roots_by_key(plan)
    assert "masks.exclusion_mask_dir.path" not in roots
    assert plan.config["masks"]["exclusion_mask_dir"]["path"] == str(trees["scratch"] / "Data/masks/avoid")
    assert sum(1 for r in plan.roots if r.source == str(trees["masks"])) == 1


def test_nested_roots_collapse_when_inner_path_comes_first(trees):
    cfg = {"exclusion_first": str(trees["masks"] / "avoid"), **_config(trees)}
    keys = [key for key, _ in cs._leaves(cfg)]
    assert keys.index("exclusion_first") < keys.index("masks.path")
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    roots = _roots_by_key(plan)
    assert "exclusion_first" not in roots
    assert roots["masks.path"].destination == str(trees["scratch"] / "Data/masks")
    assert plan.config["exclusion_first"] == str(trees["scratch"] / "Data/masks/avoid")
    assert sum(1 for r in plan.roots if r.source == str(trees["masks"])) == 1


def test_basename_collision_gets_suffix_and_reserved_names_avoided(trees):
    cfg = _config(trees)
    other = trees["persist"] / "other"
    _write(other / "masks/extra.txt", "extra")
    _write(trees["persist"] / "bundle/output/one.txt", "one")
    cfg["extra_masks"] = str(other / "masks")
    cfg["bundle"] = str(trees["persist"] / "bundle/output")
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    roots = _roots_by_key(plan)
    scratch = trees["scratch"]
    assert roots["masks.path"].destination == str(scratch / "Data/masks")
    assert roots["extra_masks"].destination == str(scratch / "Data/masks_2")
    assert roots["bundle"].destination == str(scratch / "Data/output_2")


def test_component_exact_prefix_match(trees):
    cfg = _config(trees)
    _write(trees["persist"] / "input2/file.txt", "sibling")
    _write(trees["persist"] / "NeuroSnake2/file.txt", "sibling")
    cfg["sibling_input"] = str(trees["persist"] / "input2")
    cfg["sibling_checkout"] = str(trees["persist"] / "NeuroSnake2")
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    roots = _roots_by_key(plan)
    scratch = trees["scratch"]
    assert plan.config["sibling_input"] == str(scratch / "Data/input2")
    assert roots["sibling_input"].kind == "directory"
    assert plan.config["sibling_checkout"] == str(scratch / "Data/NeuroSnake2")
    assert roots["sibling_checkout"].kind == "directory"


def test_list_values_get_indexed_keys(trees):
    cfg = _config(trees)
    _write(trees["persist"] / "extra/a.txt", "a")
    extra_dir = trees["persist"] / "extra/dir_b"
    _write(extra_dir / "b.txt", "b")
    cfg["extra"] = {"items": [str(trees["persist"] / "extra/a.txt"), str(extra_dir)]}
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    roots = _roots_by_key(plan)
    assert roots["extra.items[0]"].kind == "file"
    assert roots["extra.items[1]"].kind == "directory"
    assert plan.config["extra"]["items"][0] == str(trees["scratch"] / "Data/a.txt")
    assert plan.config["extra"]["items"][1] == str(trees["scratch"] / "Data/dir_b")


def test_scratch_placeholder_is_rejected(trees):
    cfg = _config(trees)
    cfg["tckgen"] = {"tmp": "/<path_to_scratch>/tmp"}
    message = "scratch placeholders are not supported; give persistent paths (key: tckgen.tmp)"
    with pytest.raises(StagingError, match=f"^{re.escape(message)}$"):
        build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])


def test_missing_paths_are_all_reported(trees):
    cfg = _config(trees)
    cfg["gone_a"] = "/does/not/exist/a"
    cfg["nested"] = {"gone_b": ["/does/not/exist/b"]}
    cfg["singularity"]["missing"] = "/does/not/exist/c.sif"
    with pytest.raises(StagingError) as info:
        build_plan(cfg, ["sub-01", "sub-09"], trees["scratch"], trees["checkout"])
    message = str(info.value)
    assert "gone_a" in message
    assert "nested.gone_b[0]" in message
    assert "singularity.missing" in message
    assert "sub-09" in message


@pytest.mark.parametrize("target", ["persist", "input", "checkout", "persist_parent"])
def test_generic_root_above_or_equal_to_io_or_checkout_is_rejected(trees, target):
    cfg = _config(trees)
    value = trees["persist"].parent if target == "persist_parent" else trees[target]
    cfg["extra_dir"] = str(value)
    with pytest.raises(StagingError, match="extra_dir"):
        build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])


@pytest.mark.parametrize("key", ["extra_dir", "input_path"])
@pytest.mark.parametrize("suffix", ["/input/../masks", "/./masks"])
def test_absolute_values_with_dot_components_are_rejected(trees, key, suffix):
    cfg = _config(trees)
    cfg[key] = str(trees["persist"]) + suffix
    with pytest.raises(StagingError, match=key):
        build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])


def test_templated_paths_only_allowed_under_io_or_checkout(trees):
    cfg = _config(trees)
    cfg["pattern_in"] = str(trees["input"] / "{subject}/dwi.nii.gz")
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    assert plan.config["pattern_in"] == str(trees["scratch"] / "Data/input/{subject}/dwi.nii.gz")

    cfg = _config(trees)
    cfg["pattern_out"] = str(trees["persist"] / "elsewhere/{subject}.nii")
    with pytest.raises(StagingError, match="pattern_out"):
        build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])


def test_containers_keep_their_persistent_path_and_non_paths_untouched(trees):
    cfg = _config(trees)
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    roots = _roots_by_key(plan)
    assert roots["singularity.fsl"].kind == "container"
    assert roots["singularity.fsl"].destination == str(trees["sif_fsl"])
    assert plan.config["singularity"]["fsl"] == cfg["singularity"]["fsl"]
    assert plan.config["singularity"]["mrtrix"] == cfg["singularity"]["mrtrix"]
    assert plan.config["singularity"]["env_file"] == "workflow/scripts/export_vars.sh"
    assert plan.config["singularity"]["remote"] == "docker://example/image:1"
    assert plan.config["singularity"]["enabled"] is True


def test_non_image_singularity_entries_follow_ordinary_path_rules(trees):
    cfg = _config(trees)
    cfg["singularity"]["env_file_setter"] = str(trees["checkout"] / "workflow/scripts/export_vars.sh")
    cfg["singularity"]["fs_license"] = str(trees["licence"])
    plan = build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    scratch = trees["scratch"]
    assert plan.config["singularity"]["env_file_setter"] == str(scratch / "NeuroSnake/workflow/scripts/export_vars.sh")
    assert plan.config["singularity"]["fs_license"] == str(scratch / "Data/licence.txt")
    licence_root = next(r for r in plan.roots if r.source == str(trees["licence"]))
    assert licence_root.kind == "file"


def test_missing_absolute_singularity_value_is_error(trees):
    cfg = _config(trees)
    cfg["singularity"]["fsl"] = str(trees["persist"] / "no-such.sif")
    with pytest.raises(StagingError, match="singularity.fsl"):
        build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])


def test_runtime_and_subjects_rewritten(trees):
    cfg = _config(trees)
    plan = build_plan(cfg, ["sub-02", "sub-01"], trees["scratch"], trees["checkout"])
    assert plan.config["runtime"]["mode"] == "cluster"
    assert plan.config["pipeline_settings"]["subjects"] == ["sub-02", "sub-01"]
    assert plan.config["pipeline_settings"]["compartments"] == ["striosome", "matrix"]
    assert plan.subjects == ("sub-02", "sub-01")


def test_build_plan_does_not_mutate_input_or_write(trees):
    cfg = _config(trees)
    before_cfg = copy.deepcopy(cfg)
    before = _snapshot(trees["persist"].parent, trees["scratch"])
    build_plan(cfg, ["sub-01"], trees["scratch"], trees["checkout"])
    assert cfg == before_cfg
    assert _snapshot(trees["persist"].parent, trees["scratch"]) == before


def test_stage_copies_selected_subjects_dereferenced(trees):
    link_target = trees["persist"] / "shared.bval"
    _write(link_target, "0 1000")
    (trees["input"] / "sub-01/shared.bval").symlink_to(link_target)
    plan = build_plan(_config(trees), ["sub-01"], trees["scratch"], trees["checkout"])
    stage(plan, copy_subjects=True)
    scratch = trees["scratch"]
    copied = scratch / "Data/input/sub-01/shared.bval"
    assert copied.read_text() == "0 1000"
    assert not copied.is_symlink()
    assert (scratch / "Data/input/sub-01/dwi.nii.gz").read_text() == "dwi1"
    assert not (scratch / "Data/input/sub-02").exists()
    assert (scratch / "Data/output").is_dir()


def test_stage_without_subject_copy_creates_only_input_dir(trees):
    plan = build_plan(_config(trees), ["sub-01"], trees["scratch"], trees["checkout"])
    stage(plan, copy_subjects=False)
    scratch = trees["scratch"]
    assert (scratch / "Data/input").is_dir()
    assert list((scratch / "Data/input").iterdir()) == []
    assert (scratch / "Data/output").is_dir()


def test_stage_copies_roots_and_leaves_containers_in_place(trees):
    plan = build_plan(_config(trees), ["sub-01"], trees["scratch"], trees["checkout"])
    stage(plan, copy_subjects=False)
    scratch = trees["scratch"]
    assert (scratch / "Data/masks/avoid/ventricle.nii.gz").read_text() == "avoid"
    assert (scratch / "Data/templates/MNI.nii.gz").read_text() == "mni"
    assert (scratch / "Data/licence.txt").read_text() == "licence"
    assert not (scratch / "NeuroSnake/workflow").exists()
    # Frozen provenance writers refuse symlinked inputs, so images are not linked into scratch.
    assert not (scratch / "NeuroSnake/profiles/containers/fsl.sif").exists()


def test_nothing_written_outside_scratch(trees):
    base = trees["persist"].parent
    before = _snapshot(base, trees["scratch"])
    plan = build_plan(_config(trees), ["sub-01", "sub-02"], trees["scratch"], trees["checkout"])
    stage(plan, copy_subjects=True)
    after = _snapshot(base, trees["scratch"])
    assert before == after


def _cli(args):
    return cs.main([str(a) for a in args])


def _cli_args(trees, cfg_path, tmp_path, *extra):
    return [
        "--config", cfg_path,
        "--subjects", "sub-01 sub-02",
        "--scratch", trees["scratch"],
        "--checkout", trees["checkout"],
        "--output-config", tmp_path / "out/config.yaml",
        "--plan-json", tmp_path / "out/plan.json",
        *extra,
    ]


def test_cli_dry_run_writes_config_and_plan_but_stages_nothing(trees, tmp_path):
    cfg_path = tmp_path / "study.yaml"
    cfg_path.write_text(yaml.safe_dump(_config(trees), sort_keys=False))
    assert _cli(_cli_args(trees, cfg_path, tmp_path, "--dry-run")) == 0
    assert not trees["scratch"].exists()
    rewritten = yaml.safe_load((tmp_path / "out/config.yaml").read_text())
    assert rewritten["input_path"] == str(trees["scratch"] / "Data/input")
    assert rewritten["pipeline_settings"]["subjects"] == ["sub-01", "sub-02"]
    plan = json.loads((tmp_path / "out/plan.json").read_text())
    assert plan["subjects"] == ["sub-01", "sub-02"]
    assert plan["output_destination"] == str(trees["output"])
    kinds = {r["kind"] for r in plan["roots"]}
    assert {"checkout", "input", "output", "directory", "file", "container"} <= kinds
    assert set(plan["roots"][0]) == {"key", "source", "destination", "kind"}


def test_cli_stages_and_writes(trees, tmp_path):
    cfg_path = tmp_path / "study.yaml"
    cfg_path.write_text(yaml.safe_dump(_config(trees), sort_keys=False))
    assert _cli(_cli_args(trees, cfg_path, tmp_path)) == 0
    assert (trees["scratch"] / "Data/input/sub-02/dwi.nii.gz").read_text() == "dwi2"
    assert (trees["scratch"] / "Data/output").is_dir()


def test_cli_staging_error_exits_2_and_writes_nothing(trees, tmp_path, capsys):
    cfg = _config(trees)
    cfg["broken"] = "/does/not/exist"
    cfg_path = tmp_path / "study.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    assert _cli(_cli_args(trees, cfg_path, tmp_path)) == 2
    assert "broken" in capsys.readouterr().err
    assert not (tmp_path / "out/config.yaml").exists()
    assert not (tmp_path / "out/plan.json").exists()
    assert not trees["scratch"].exists()


def test_cli_stage_copy_error_exits_2_with_one_line_naming_root(trees, tmp_path, capsys):
    (trees["masks"] / "dangling.nii.gz").symlink_to(tmp_path / "missing.nii.gz")
    cfg_path = tmp_path / "study.yaml"
    cfg_path.write_text(yaml.safe_dump(_config(trees), sort_keys=False))
    assert _cli(_cli_args(trees, cfg_path, tmp_path)) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("error: ")
    assert "masks.path" in lines[0]


def test_cli_no_copy_subjects_flag(trees, tmp_path):
    cfg_path = tmp_path / "study.yaml"
    cfg_path.write_text(yaml.safe_dump(_config(trees), sort_keys=False))
    assert _cli(_cli_args(trees, cfg_path, tmp_path, "--no-copy-subjects")) == 0
    assert (trees["scratch"] / "Data/input").is_dir()
    assert list((trees["scratch"] / "Data/input").iterdir()) == []
