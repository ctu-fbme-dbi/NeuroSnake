# Optional NIfTI export for the MRtrix competitive tractography maps.
#
# The MRtrix path writes its density / ratio / WTA maps as .mif, which only mrview
# reads. This additive stage (off by default; enabled with the top-level
# `mrtrix_nifti_export: true` config flag) converts every convertible .mif for a
# (hemisphere, alg) competitive unit into .nii.gz under a `nifti/` subdirectory, so
# the maps can be opened in fsleyes / freeview / ITK-SNAP alongside the FSL outputs.
#
# It is purely additive: it consumes the combine rule's manifest (a reliable
# "results are complete" marker) and writes new, non-colliding `nifti/` dirs — the
# existing .mif outputs are untouched.


def _mrtrix_nifti_source_manifest(wc):
    _, weighting = parse_mode_suffix(wc.mode_suffix)
    if wc.tr_type == "st" and weighting is not None:
        raise ValueError(
            "P3 weighted ST already emits sealed canonical NIfTI maps; the "
            "legacy MIF export rule is not a valid producer for that namespace."
        )
    return (
        f"{wc.output_path}/{wc.subject}/mrtrix_tract_{wc.tr_type}/"
        f"{wc.hemisphere}_{wc.alg}{wc.mode_suffix}_results/"
        "compartment_voxels_manifest.tsv"
    )


def _mrtrix_nifti_authenticated_raw_maps(wc):
    """Declare every current CT raw map that the source manifest authenticates."""
    _, weighting = parse_mode_suffix(wc.mode_suffix)
    if wc.tr_type == "ct" and weighting in {"unit", "path_length"}:
        return get_mrtrix_competitive_compartment_raw_paths_ct(wc)
    return []


def _mrtrix_nifti_authenticated_derived_maps(wc):
    """Declare current CT ratio/voxel/shared products in verifier order."""
    _, weighting = parse_mode_suffix(wc.mode_suffix)
    if wc.tr_type != "ct" or weighting not in {"unit", "path_length"}:
        return []
    paths = []
    for compartment in get_configured_compartments():
        paths.extend(
            (
                get_mrtrix_competitive_compartment_ratio_path(
                    wc, "ct", compartment
                ),
                get_mrtrix_competitive_compartment_voxels_path(
                    wc, "ct", compartment
                ),
            )
        )
    paths.extend(
        (
            get_mrtrix_competitive_indexed_voxels_path(wc, "ct"),
            get_mrtrix_competitive_density_total_path(wc, "ct"),
            get_mrtrix_competitive_dominant_ratio_path(wc, "ct"),
            get_mrtrix_competitive_wta_max_path(wc, "ct"),
        )
    )
    return paths


def _mrtrix_nifti_authenticated_seal(wc):
    """Declare the artifact-local seal opened by the current CT verifier."""
    _, weighting = parse_mode_suffix(wc.mode_suffix)
    if wc.tr_type != "ct" or weighting not in {"unit", "path_length"}:
        return []
    return os.path.join(
        get_mrtrix_competitive_results_dir(wc, "ct"),
        P3_BUNDLE_SEAL_FILENAME,
    )


rule mrtrix_competitive_results_to_nifti:
    wildcard_constraints:
        tr_type="ct|st",
        mode_suffix="_competitive|_competitive_weight-(?:unit|path_length)",
    input:
        manifest=_mrtrix_nifti_source_manifest,
        authenticated_raw_maps=_mrtrix_nifti_authenticated_raw_maps,
        authenticated_derived_maps=_mrtrix_nifti_authenticated_derived_maps,
        authenticated_seal=_mrtrix_nifti_authenticated_seal,
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
        connectivity_weighting=lambda w: parse_mode_suffix(w.mode_suffix)[1] or "",
    output:
        results_nifti=directory("{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{alg}{mode_suffix}_results/nifti"),
        shared_nifti=directory("{output_path}/{subject}/mrtrix_tract_{tr_type}/{hemisphere}_{alg}{mode_suffix}/nifti"),
    threads: lambda w: get_resource('mrtrix_results_to_nifti', 'threads', 'light', 2)
    resources:
        mem_mb=lambda w, attempt: get_resource('mrtrix_results_to_nifti', 'mem_mb', 'light', 2000) * attempt,
        runtime=lambda w, attempt: get_resource('mrtrix_results_to_nifti', 'runtime', 'light', 30) * attempt
    container: config['singularity'].get('mrtrix')
    run:
        import glob
        import json
        import os

        results_dir = os.path.dirname(str(input.manifest))
        source_identity = None
        if wildcards.tr_type == "ct":
            source_identity = verify_mrtrix_ct_compartment_manifest(
                str(input.manifest),
                expected_weighting=params.connectivity_weighting or None,
                expected_raw_maps=list(input.authenticated_raw_maps) or None,
                expected_derived_maps=(
                    list(input.authenticated_derived_maps) or None
                ),
                expected_compartments=get_configured_compartments(),
                expected_artifact_identity={
                    "subject": str(wildcards.subject),
                    "hemisphere": str(wildcards.hemisphere),
                    "registration_backend": str(wildcards.alg),
                },
                allow_legacy=not bool(params.connectivity_weighting),
            )
        # sibling shared tractography dir ({hemisphere}_{alg}{mode_suffix}), plus the
        # optional compartment_quant equal-volume dir if it was produced.
        base_dir = results_dir[: -len("_results")]
        source_dirs = [results_dir, base_dir, base_dir + "_equalvol"]

        shell("source {params.env_file_setter} {threads}")
        for src in source_dirs:
            if not os.path.isdir(src):
                continue
            dst = os.path.join(src, "nifti")
            os.makedirs(dst, exist_ok=True)
            for mif in sorted(glob.glob(os.path.join(src, "*.mif"))):
                out = os.path.join(dst, os.path.basename(mif)[:-len(".mif")] + ".nii.gz")
                shell(f'mrconvert "{mif}" "{out}" -force -quiet')
            if source_identity is not None:
                provenance = {
                    "source_manifest_schema_version": source_identity.schema_version,
                    "connectivity_weighting": source_identity.connectivity_weighting,
                    "raw_unit": source_identity.raw_unit,
                    "p3_seal_path": source_identity.p3_seal_path,
                    "p3_seal_sha256": source_identity.p3_seal_sha256,
                    "source_raw_sha256": source_identity.raw_sha256_by_compartment,
                    "source_result_sha256": source_identity.result_sha256_by_role,
                }
                with open(os.path.join(dst, "p3_source_identity.json"), "w") as fh:
                    json.dump(provenance, fh, indent=2, sort_keys=True)
                    fh.write("\n")
