import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compose_config import deep_merge, compose  # noqa: E402
from config_stage_selector import StageSelectorError  # noqa: E402


def test_nested_mapping_merges_keywise():
    a = {"dwi": {"phase_pair": ["AP", "PA"], "rpe_mode": "all"}, "threads": 15}
    b = {"dwi": {"phase_pair": ["LR", "RL"]}}
    m = deep_merge(a, b)
    assert m["dwi"]["phase_pair"] == ["LR", "RL"]
    assert m["dwi"]["rpe_mode"] == "all"
    assert m["threads"] == 15


def test_list_and_scalar_replace_wholesale():
    assert deep_merge({"r": ["a", "b"]}, {"r": ["c"]})["r"] == ["c"]
    assert deep_merge({"n": 1}, {"n": 2})["n"] == 2


def test_absent_key_stays_absent():
    # A dataset without multishell must leave the key absent for bvals auto-detection
    m = deep_merge({"threads": 15}, {"dwi_preprocessing": {"phase_pair": ["AP", "PA"]}})
    assert "multishell" not in m


def test_compose_orders_layers(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("threads: 15\ndwi_preprocessing:\n  rpe_mode: all\n")
    ds = tmp_path / "ds.yaml"
    ds.write_text("dwi_preprocessing:\n  phase_pair: [AP, PA]\n")
    merged = compose([str(base), str(ds)])
    assert merged["threads"] == 15
    assert merged["dwi_preprocessing"] == {"rpe_mode": "all", "phase_pair": ["AP", "PA"]}


def test_lone_legacy_selector_is_normalized_and_warned(tmp_path, capsys):
    legacy = tmp_path / "legacy.yaml"
    unrelated = tmp_path / "unrelated.yaml"
    legacy.write_text("enabled_rules: [preprocess]\n")
    unrelated.write_text("threads: 4\n")

    merged = compose([str(legacy), str(unrelated)])

    assert merged["enabled_stages"] == ["preprocess"]
    assert "enabled_rules" not in merged
    assert "stage-selector-deprecated" in capsys.readouterr().err


def test_explicit_enabled_stages_null_is_rejected_per_layer(tmp_path):
    layer = tmp_path / "null.yaml"
    layer.write_text("enabled_stages: null\n")

    with pytest.raises(StageSelectorError, match="stage-selector-null"):
        compose([str(layer)])


def test_mixed_selector_keys_are_rejected_in_one_layer(tmp_path):
    layer = tmp_path / "mixed.yaml"
    layer.write_text("enabled_stages: [preprocess]\nenabled_rules: [bedpostx_gpu]\n")

    with pytest.raises(StageSelectorError, match="stage-selector-conflict"):
        compose([str(layer)])


def test_legacy_overlay_is_normalized_and_replaces_canonical_base(tmp_path, capsys):
    canonical = tmp_path / "canonical.yaml"
    legacy = tmp_path / "legacy.yaml"
    canonical.write_text("enabled_stages: [preprocess]\n")
    legacy.write_text("enabled_rules: [bedpostx_gpu]\n")

    merged = compose([str(canonical), str(legacy)])

    assert merged["enabled_stages"] == ["bedpostx_gpu"]
    assert "enabled_rules" not in merged
    assert "stage-selector-deprecated" in capsys.readouterr().err


def test_canonical_overlay_replaces_normalized_legacy_base(tmp_path, capsys):
    legacy = tmp_path / "legacy.yaml"
    canonical = tmp_path / "canonical.yaml"
    legacy.write_text("enabled_rules: [preprocess]\n")
    canonical.write_text("enabled_stages: [bedpostx_gpu]\n")

    merged = compose([str(legacy), str(canonical)])

    assert merged["enabled_stages"] == ["bedpostx_gpu"]
    assert "enabled_rules" not in merged
    assert "stage-selector-deprecated" in capsys.readouterr().err
