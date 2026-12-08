import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config_stage_selector import (  # noqa: E402
    StageSelectorError,
    canonicalize_stage_selector,
    config_uses_freesurfer,
    resolve_enabled_stages,
)


def test_canonical_empty_list_is_valid():
    stages, key = resolve_enabled_stages({"enabled_stages": []})
    assert stages == []
    assert key == "enabled_stages"


def test_canonical_null_does_not_fall_back_to_legacy():
    with pytest.raises(StageSelectorError, match="stage-selector-conflict"):
        resolve_enabled_stages(
            {"enabled_stages": None, "enabled_rules": ["preprocess"]}
        )


def test_canonical_null_alone_is_invalid():
    with pytest.raises(StageSelectorError, match="stage-selector-null"):
        resolve_enabled_stages({"enabled_stages": None})


def test_legacy_alias_is_canonicalized_with_warning():
    warnings = []
    normalized = canonicalize_stage_selector(
        {"enabled_rules": ["preprocess"]},
        warn=warnings.append,
    )
    assert normalized == {"enabled_stages": ["preprocess"]}
    assert len(warnings) == 1
    assert "stage-selector-deprecated" in warnings[0]


@pytest.mark.parametrize(
    "stage",
    [
        "seed_mni2dwi_fs",
        {"seed_mni2dwi": ["ants", "fs"]},
        {"seed_mni2dwi": {"algorithms": ["fs"]}},
        {"seed_mni2dwi": {"backends": "fs"}},
    ],
)
def test_freesurfer_preflight_reads_canonical_enabled_stages(stage):
    assert config_uses_freesurfer({"enabled_stages": [stage]}) is True


def test_freesurfer_preflight_does_not_require_fs_for_ants_only():
    cfg = {
        "enabled_stages": [{"seed_mni2dwi": ["ants"]}],
        "mask_registration_fs": {"t1_to_dwi_backend": "fsl"},
        "WTA_tractography": {
            "engines": {"fsl": {"enabled": True, "mask_algs": ["ants"]}}
        },
    }
    assert config_uses_freesurfer(cfg) is False


def test_inactive_fs_backend_setting_does_not_require_a_license():
    cfg = {
        "enabled_stages": [{"seed_mni2dwi": ["ants"]}],
        "mask_registration_fs": {"t1_to_dwi_backend": "fs"},
    }
    assert config_uses_freesurfer(cfg) is False


def test_freesurfer_preflight_still_checks_wta_mask_backends():
    cfg = {
        "enabled_stages": [],
        "WTA_tractography": {
            "engines": {"fsl": {"enabled": True, "mask_algs": ["fs"]}}
        },
    }
    assert config_uses_freesurfer(cfg) is True


def test_freesurfer_preflight_uses_runtime_default_enabled_for_wta_engine():
    cfg = {
        "enabled_stages": [],
        "WTA_tractography": {
            "fsl": {"mask_algs": ["fs"], "target_types": ["composite"]}
        },
    }
    assert config_uses_freesurfer(cfg) is True


def test_freesurfer_preflight_accepts_disabled_boolean_wta_engine():
    cfg = {
        "enabled_stages": [],
        "WTA_tractography": {"engines": {"fsl": False, "mrtrix": False}},
    }
    assert config_uses_freesurfer(cfg) is False
