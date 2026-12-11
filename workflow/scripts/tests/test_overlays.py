import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compose_config import compose  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1].parent / "configs"


def _compose(ds, env, combo):
    return compose(
        [
            str(CONFIGS / "base.yaml"),
            str(CONFIGS / "datasets" / f"{ds}.yaml"),
            str(CONFIGS / "environments" / f"{env}.yaml"),
            str(CONFIGS / "combos" / f"{combo}.yaml"),
        ]
    )


def test_hcp_striosome():
    c = _compose("hcp", "wsl", "striosome_matrix")
    assert c["dwi_preprocessing"]["phase_pair"] == ["LR", "RL"]
    assert c["dwi_preprocessing"]["hcp_pipeline"] == "HCP_1200"
    assert c["dwi_preprocessing"]["eddy_mem_mb"] == 42000
    assert c["dwi_preprocessing"]["eddy_runtime_min"] == 1440
    assert c["multishell"] is True
    assert c["input_data"]["processing_level"] == "raw"
    assert c["input_data"]["raw"]["gradient_geometry_correction"] == (
        "not_applied_by_NeuroSnake"
    )


def test_hcp_single_run_has_lighter_eddy_hint():
    c = _compose("hcp_dir95", "wsl", "striosome_matrix")
    assert c["dwi_preprocessing"]["eddy_mem_mb"] == 32000
    assert c["dwi_preprocessing"]["eddy_runtime_min"] == 720


def test_hcp_preprocessed_import_overlay():
    c = _compose("hcp_preprocessed", "wsl", "striosome_matrix")
    assert c["input_data"]["processing_level"] == "hcp_preprocessed"
    assert c["input_data"]["hcp_preprocessed"]["reuse_bedpostx"] is False
    assert c["input_data"]["hcp_preprocessed"]["data"] == "data.nii.gz"
    assert c["dwi_preprocessing"]["hcp_pipeline"] == "HCP_1200"
    assert c["multishell"] is True


def test_hcp_preprocessed_bedpostx_overlay():
    c = _compose("hcp_preprocessed_bedpostx", "wsl", "striosome_matrix")
    assert c["input_data"]["processing_level"] == "hcp_preprocessed"
    assert c["input_data"]["hcp_preprocessed"]["reuse_bedpostx"] is True


def test_wsl_env_roots():
    c = _compose("hcp", "wsl", "striosome_matrix")
    assert c["masks"]["path"] == "/data/study/neurosnake/masks"
    assert c["runtime"]["mode"] == "local"
    assert c["singularity"]["fsl"] == "profiles/containers/neurosnake-core.sif"


def test_thalamus_combo_scaffold():
    c = _compose("hcp", "wsl", "thalamus")
    stages = c["enabled_stages"]
    assert stages[0] == "preprocess"
    # thalamus enables the freesurfer (fs) mask family in registration stages,
    # unlike striosome_matrix which comments it out.
    assert {"seed_mni2dwi": ["ants", "fsl", "fs"]} in stages
    assert "exclusion_masks_ants" in stages
    assert c["WTA_tractography"]["engines"]["fsl"]["target_types"] == ["single"]
    assert c["WTA_tractography"]["engines"]["mrtrix"]["target_types"] == ["single"]
    assert c["connectivity_weighting"] == "unit"
    assert c["tckgen"]["profile"] == "p3_native_union_stop"
    assert c["connectivity_parcellation"]["enabled"] is True
    assert "canonical_targets" not in c["connectivity_parcellation"]
    assert c["thalamic_nuclei_reference"]["enabled"] is False
    assert c["thalamic_nuclei_reference"]["atlas_version"] == "v13"
    assert c["thalamic_convergence"]["enabled"] is False
    assert c["thalamic_convergence"]["mode"] == "competitive"


def test_presets_leave_the_licence_to_the_environment_overlay():
    # Presets are composed after the environment overlay, so any value here,
    # even an empty one, would replace the site's licence path.
    import yaml

    for preset in sorted((CONFIGS / "combos").glob("*.yaml")) + sorted(
        (CONFIGS / "defaults").glob("*.yaml")
    ):
        data = yaml.safe_load(preset.read_text()) or {}
        assert "fs_license" not in (data.get("singularity") or {}), preset.name


def test_raw_hcp_accepts_the_quaternion_precision_of_the_qform_and_other_datasets_do_not():
    """Decision D2: `accept` is a property of the dataset, never the default."""
    import yaml

    base = yaml.safe_load((CONFIGS / "base.yaml").read_text())
    assert base["quality_control"]["qform_quaternion_precision"] == "error"

    raw_hcp = _compose("hcp", "wsl", "thalamus")
    assert raw_hcp["quality_control"]["qform_quaternion_precision"] == "accept"
    # The overlay changes one key; the rest of the block still comes from the base.
    assert raw_hcp["quality_control"]["affine_tolerance_mm"] == base["quality_control"]["affine_tolerance_mm"]
    assert set(raw_hcp["quality_control"]) == set(base["quality_control"])

    for unknown in ("clinical", "hcp_dir95", "hcp_dir96", "hcp_dir97", "hcp_preprocessed"):
        composed = _compose(unknown, "wsl", "striosome_matrix")
        assert composed["quality_control"]["qform_quaternion_precision"] == "error", unknown
