"""Source contracts for portable execution scope across launcher surfaces."""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "workflow/scripts"


def _source(name: str) -> str:
    return (SCRIPTS / name).read_text(encoding="utf-8")


def test_local_launcher_delegates_application_behavior_to_typed_cli():
    source = _source("start_neurosnake.sh")

    assert "-m neurosnake" in source
    assert 'mode="plan"' in source
    assert "snakemake --" not in source
    assert "execution_scope.py" not in source
    assert "EXTRA_SNAKEMAKE_ARGS" not in source


def test_partial_checkpoint_is_skipped_only_during_touch_reconciliation():
    source = (
        ROOT / "workflow/rules_singularity/p_tractography/target_parcellation.smk"
    ).read_text(encoding="utf-8")

    assert "if not os.path.exists(output_manifest):" in source
    assert "if workflow.touch:" in source
    assert "return []" in source
    assert "raise FileNotFoundError(output_manifest)" in source


def test_active_code_does_not_import_from_a_workspace_directory():
    for root in ("rules_singularity", "lib", "scripts", "analyzes"):
        for path in (ROOT / "workflow" / root).rglob("*"):
            if path.suffix in {".py", ".smk", ".sh"}:
                assert "workspace/" not in path.read_text(encoding="utf-8"), path


def test_p3prod_package_modules_are_present():
    for filename in (
        "analysis.py",
        "cli.py",
        "constants.py",
        "ledger.py",
        "masks.py",
        "output.py",
        "streaming.py",
    ):
        assert (ROOT / "workflow/lib/p3prod" / filename).is_file()


@pytest.mark.parametrize(
    ("relative_path", "expected_rendered_commands", "expected_gpu_slots"),
    [
        ("p_tractography/fsl/prob_t_fsl_st.smk", 2, 4),
        ("p_tractography/fsl/prob_t_fsl_ct.smk", 2, 4),
        ("p_tractography/quant/reverse_tract.smk", 1, 1),
    ],
)
def test_every_probtrackx_rule_gates_its_global_gpu_slot_on_the_backend(
    relative_path, expected_rendered_commands, expected_gpu_slots
):
    source = (ROOT / "workflow/rules_singularity" / relative_path).read_text(
        encoding="utf-8"
    )

    # Legacy rules retain their verbatim rendered commands. Weighted producers
    # execute one canonical argv inside their receipt transaction; its exact
    # shape is tested structurally because ``run:`` commands are not rendered.
    # The executable is now backend-selected, so the rendered command carries
    # the resolved binary rather than a hardcoded probtrackx2_gpu.
    assert (
        source.count("{params.probtrackx_bin} --rseed") == expected_rendered_commands
    )
    assert "probtrackx2_gpu" not in source

    # Every probtrackx rule must still reserve a global GPU slot whenever it
    # actually runs on the GPU; get_probtrackx_gpu_slots() returns 1 for the
    # gpu backend and 0 for cpu, so oversubscription remains impossible.
    assert (
        source.count("gpu_slots=lambda w: get_probtrackx_gpu_slots()")
        == expected_gpu_slots
    )
    assert source.count("gpu=lambda w: get_probtrackx_gpu_slots()") == (
        expected_gpu_slots
    )


def test_probtrackx_gpu_slot_helper_reserves_a_slot_only_on_the_gpu_backend():
    source = (
        ROOT / "workflow/rules_singularity/functions.smk"
    ).read_text(encoding="utf-8")
    block = source.split("def get_probtrackx_gpu_slots", 1)[1].split("\n\ndef ", 1)[0]
    assert 'return 1 if get_probtrackx_compute() == "gpu" else 0' in block


def test_eddy_gpu_resource_is_optional_for_cpu_fallback():
    functions = (
        ROOT / "workflow/rules_singularity/functions.smk"
    ).read_text(encoding="utf-8")
    block = functions.split("def get_eddy_gpu_slots", 1)[1].split(
        "\n\ndef ", 1
    )[0]
    assert "get('eddy_gpu_slots', 0)" in block

    for name in ("preprocess_ss.smk", "preprocess_ms.smk"):
        source = (
            ROOT / "workflow/rules_singularity/preprocess" / name
        ).read_text(encoding="utf-8")
        assert "gpu=lambda w: get_eddy_gpu_slots()" in source
        assert "gpu_slots=lambda w: get_eddy_gpu_slots()" in source


def test_mrtrix_tckgen_rules_scope_seed_and_emit_controlled_records():
    for name in ("prob_t_mrtrix_st.smk", "prob_t_mrtrix_ct.smk"):
        source = (
            ROOT / "workflow/rules_singularity/p_tractography/mrtrix" / name
        ).read_text(encoding="utf-8")

        assert source.count("{params.rng_prefix} tckgen") == 3
        assert source.count("{params.rng_record_command}") == 3
        assert '_competitive_weighted:' in source
        assert 'mode_suffix="(?:_competitive)?"' in source
        assert 'mode_suffix="_competitive_weight-(?:unit|path_length)"' in source
        assert "export MRTRIX_RNG_SEED" not in source


def test_active_fsl_definitions_default_pinned_and_accept_build_overrides():
    fsl = (ROOT / "profiles/definitions/fsl.def").read_text(encoding="utf-8")
    mrtrix = (ROOT / "profiles/definitions/mrtrix_with_fsl.def").read_text(
        encoding="utf-8"
    )

    for source in (fsl, mrtrix):
        assert "%arguments" in source
        assert "FSL_VERSION=6.0.7.22" in source
        assert "{{ FSL_VERSION }}" in source
        assert 'requested_fsl" = "latest"' not in source
        assert "FSL_VERSION must be a numeric release" in source
        assert "org.neurosnake.fsl.requested-version {{ FSL_VERSION }}" in source
        assert "test -x /opt/fsl/bin/probtrackx2_gpu" in source
    assert "MRTRIX_VERSION=3.0.8" in mrtrix
    assert "{{ MRTRIX_VERSION }}" in mrtrix
    assert "https://github.com/MRtrix3/mrtrix3/releases/latest" in mrtrix


def test_combined_freesurfer_definitions_default_pinned_with_exact_overrides():
    for name in ("freesurfer.def", "freesurfer_fsl_ants.def"):
        source = (ROOT / "profiles/definitions" / name).read_text(encoding="utf-8")
        assert "FREESURFER_VERSION=8.1.0" in source
        assert "FSL_VERSION=6.0.7.22" in source
        assert "{{ FREESURFER_VERSION }}" in source
        assert "{{ FSL_VERSION }}" in source
        assert "freesurfer_ubuntu22-${resolved_freesurfer}_amd64.deb" in source
        assert "/usr/local/fsl/etc/fslversion" in source
        assert "test -x /usr/local/freesurfer/current/bin/mri_synthstrip" in source

    combined = (ROOT / "profiles/definitions/freesurfer_fsl_ants.def").read_text(
        encoding="utf-8"
    )
    assert "ANTS_VERSION=2.6.5" in combined
    assert "{{ ANTS_VERSION }}" in combined


def test_ants_and_mrtrix_ants_definitions_default_pinned_with_overrides():
    ants = (ROOT / "profiles/definitions/ants.def").read_text(encoding="utf-8")
    combined = (ROOT / "profiles/definitions/mrtrix_with_ants.def").read_text(
        encoding="utf-8"
    )

    for source in (ants, combined):
        assert "ANTS_VERSION=2.6.5" in source
        assert "{{ ANTS_VERSION }}" in source
        assert "https://github.com/ANTsX/ANTs/releases/latest" in source
        assert "org.neurosnake.ants.requested-version {{ ANTS_VERSION }}" in source
    assert "MRTRIX_VERSION=3.0.8" in combined
    assert "{{ MRTRIX_VERSION }}" in combined


def test_generic_fsl_builder_passes_versions_while_validation_profile_remains_frozen():
    builder = _source("build_fsl_containers.sh")

    assert 'fsl_version="${FSL_VERSION:-6.0.7.22}"' in builder
    assert 'mrtrix_version="${MRTRIX_VERSION:-3.0.8}"' in builder
    assert '--build-arg "FSL_VERSION=$fsl_version"' in builder
    assert '--build-arg "MRTRIX_VERSION=$mrtrix_version"' in builder
    assert "--require-same-fsl" in builder
    assert "--expected-mrtrix" in builder


