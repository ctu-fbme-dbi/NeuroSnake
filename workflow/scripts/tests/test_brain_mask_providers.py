from pathlib import Path
import sys

import pytest


WORKFLOW_LIB = Path(__file__).resolve().parents[2] / "lib"
WORKFLOW_SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKFLOW_LIB))
sys.path.insert(0, str(WORKFLOW_SCRIPTS))

from brain_mask_config import synthstrip_requirement  # noqa: E402
from neurosnake.brain_masks import (  # noqa: E402
    LEGACY_DWI_BRAIN_MASK_PROVIDERS,
    dwi_brain_mask_filename,
    get_dwi_brain_mask_provider,
    resolve_dwi_brain_mask_providers,
)


ROOT = Path(__file__).resolve().parents[3]


def test_omitted_setting_preserves_historical_consumer_routing():
    assert resolve_dwi_brain_mask_providers({}) == LEGACY_DWI_BRAIN_MASK_PROVIDERS


@pytest.mark.parametrize("provider", ["fsl", "ants", "synthstrip"])
def test_scalar_provider_applies_to_every_consumer(provider):
    resolved = resolve_dwi_brain_mask_providers(
        {"pipeline_settings": {"dwi_brain_mask": provider}}
    )
    assert set(resolved.values()) == {provider}


def test_compatibility_provider_aliases_are_canonicalized():
    assert get_dwi_brain_mask_provider(
        {"pipeline_settings": {"dwi_brain_mask": "bet"}}, "quant"
    ) == "fsl"
    assert get_dwi_brain_mask_provider(
        {"pipeline_settings": {"dwi_brain_mask": "freesurfer"}},
        "fsl_tractography",
    ) == "synthstrip"


def test_mapping_supports_default_and_consumer_override():
    config = {
        "pipeline_settings": {
            "dwi_brain_mask": {
                "default": "synthstrip",
                "bedpostx": "ants",
            }
        }
    }
    assert resolve_dwi_brain_mask_providers(config) == {
        "bedpostx": "ants",
        "fsl_tractography": "synthstrip",
        "quant": "synthstrip",
    }


def test_mapping_without_default_overrides_only_named_consumer():
    config = {
        "pipeline_settings": {"dwi_brain_mask": {"quant": "synthstrip"}}
    }
    assert resolve_dwi_brain_mask_providers(config) == {
        **LEGACY_DWI_BRAIN_MASK_PROVIDERS,
        "quant": "synthstrip",
    }


@pytest.mark.parametrize(
    "setting, pattern",
    [
        ({"unknown": "ants"}, "unsupported keys"),
        ({"quant": "watershed"}, "Expected one of"),
        (True, "one of"),
    ],
)
def test_invalid_settings_fail_early(setting, pattern):
    with pytest.raises(ValueError, match=pattern):
        resolve_dwi_brain_mask_providers(
            {"pipeline_settings": {"dwi_brain_mask": setting}}
        )


def test_provider_filename_is_explicit_and_validated():
    assert dwi_brain_mask_filename("freesurfer") == (
        "mean_b0_brain_mask_synthstrip.nii.gz"
    )
    with pytest.raises(ValueError, match="Expected one of"):
        dwi_brain_mask_filename("unknown")


def test_workflow_consumers_use_the_shared_routing_contract():
    bedpost = (ROOT / "workflow/rules_singularity/bedpostX.smk").read_text()
    st = (
        ROOT
        / "workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_st.smk"
    ).read_text()
    ct = (
        ROOT
        / "workflow/rules_singularity/p_tractography/fsl/prob_t_fsl_ct.smk"
    ).read_text()
    reverse = (
        ROOT
        / "workflow/rules_singularity/p_tractography/quant/reverse_tract.smk"
    ).read_text()
    tensor = (
        ROOT
        / "workflow/rules_singularity/p_tractography/quant/tensor_fit.smk"
    ).read_text()

    assert 'get_dwi_brain_mask_input(w, "bedpostx")' in bedpost
    # Legacy and weighted competitive/independent producers each route the
    # exact mask, so every ST/CT file has four producer-side consumers.
    assert st.count('get_dwi_brain_mask_input(w, "fsl_tractography")') == 4
    assert ct.count('get_dwi_brain_mask_input(w, "fsl_tractography")') == 4
    for source, tractography_type in ((st, "st"), (ct, "ct")):
        assert "checkpoint run_weighted_" in source
        assert "prob_tractography_fsl_competitive" in source
        assert "prob_tractography_fsl_independent" in source
        assert f"record_weighted_probtrackx_{tractography_type}" not in source
    assert 'get_dwi_brain_mask_input(w, "quant")' in reverse
    assert tensor.count('get_dwi_brain_mask_input(w, "quant")') == 2


def test_synthstrip_rule_and_existing_freesurfer_images_are_contract_checked():
    masks = (
        ROOT / "workflow/rules_singularity/masks_processing/masks.smk"
    ).read_text()
    assert "rule b0_brain_mask_synthstrip:" in masks
    assert "mri_synthstrip" in masks
    assert "mean_b0_brain_mask_synthstrip.nii.gz" in masks

    for name in ("freesurfer.def", "freesurfer_fsl_ants.def"):
        definition = (ROOT / "profiles/definitions" / name).read_text()
        assert "test -x /usr/local/freesurfer/current/bin/mri_synthstrip" in definition


def test_synthstrip_container_requirement_covers_every_selection_surface():
    container = "/containers/freesurfer.sif"
    base = {
        "singularity": {"synthstrip": container},
        "enabled_stages": [],
    }
    assert synthstrip_requirement(base) is None

    t1 = {
        **base,
        "pipeline_settings": {"t1_brain_extraction": "synthstrip"},
    }
    assert synthstrip_requirement(t1) == (
        container,
        ("pipeline_settings.t1_brain_extraction",),
    )

    dwi = {
        **base,
        "pipeline_settings": {"dwi_brain_mask": "synthstrip"},
    }
    dwi_container, dwi_reasons = synthstrip_requirement(dwi)
    assert dwi_container == container
    assert dwi_reasons == (
        "pipeline_settings.dwi_brain_mask[bedpostx,fsl_tractography,quant]",
    )

    validation = {**base, "enabled_stages": ["synthstrip_validation"]}
    assert synthstrip_requirement(validation) == (
        container,
        ("enabled_stages[synthstrip_validation]",),
    )
