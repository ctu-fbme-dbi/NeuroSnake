"""
mask_creation.smk — Synthetic mask generation rules.

Rules here create geometry-based masks from MNI-space templates,
without requiring subject-specific data.

Currently implemented:
  create_midline_mask_fsl    – sagittal midline strip via FSL tools  (NIfTI output)
  create_midline_mask_mrtrix – sagittal midline strip via MRtrix tools (.mif + NIfTI output)

Both rules read `midline_mask.half_width_voxels` from config to control the
width of the exclusion strip (N voxels on each side of x=0 in MNI space).
Reasonable range: 3–15 voxels (1 voxel = 1 mm for the standard 1 mm MNI template).

The output masks are in MNI space; register them to DWI space with the
mni2dwi_exclusion_ants / _fsl rules before using in probtrackx / tckgen.
"""

_MIDLINE_HW = config.get("midline_mask", {}).get("half_width_voxels", 5)
_MNI_TEMPLATE = str(Path(config["fsl_templates"]) / "MNI152_T1_1mm.nii.gz")


# ── FSL-based rule ────────────────────────────────────────────────────────────

rule create_midline_mask_fsl:
    """
    Build a bilateral sagittal-midline exclusion mask using FSL tools.

    Strategy (no Python/nibabel required):
      1. fslval   – read dim_x from the MNI template header
      2. fslmaths – create a uniform-ones image of the same geometry
      3. fslroi   – carve out three strips: left zeros | midline ones | right zeros
      4. fslmerge – reassemble along x into a full-FOV binary mask

    The midline voxel is estimated as dim_x // 2, which corresponds to x ≈ 0 mm
    in standard FSL 1 mm MNI space (182 voxels → midline at voxel 91).
    """
    input:
        mni_template=_MNI_TEMPLATE
    output:
        midline_mask="{output_path}/{subject}/masks/midline_mask_fsl.nii.gz"
    params:
        half_width=_MIDLINE_HW,
        env_file_setter=lambda w: config["singularity"].get("env_file_setter", "")
    container: config["singularity"].get("fsl")
    threads: 1
    shell:
        """
        source {params.env_file_setter} {threads}
        mkdir -p "$(dirname {output.midline_mask})"
        tmp_dir=$(dirname {output.midline_mask})

        # Read MNI template dimensions
        dim_x=$(fslval {input.mni_template} dim1)
        dim_y=$(fslval {input.mni_template} dim2)
        dim_z=$(fslval {input.mni_template} dim3)

        half_width={params.half_width}
        midline=$(( dim_x / 2 ))
        x_start=$(( midline - half_width ))
        strip_width=$(( half_width * 2 ))
        right_start=$(( midline + half_width ))
        right_width=$(( dim_x - right_start ))

        echo "Midline mask (FSL): dim_x=$dim_x  midline=$midline  half_width=$half_width  strip=[$x_start, $right_start)"

        # 1. Uniform-ones image (same geometry as MNI template)
        fslmaths {input.mni_template} -mul 0 -add 1 "$tmp_dir/mln_ones"

        # 2. Carve three strips along x
        fslroi "$tmp_dir/mln_ones" "$tmp_dir/mln_left"  \
            0            $x_start     0 $dim_y 0 $dim_z
        fslroi "$tmp_dir/mln_ones" "$tmp_dir/mln_strip" \
            $x_start     $strip_width 0 $dim_y 0 $dim_z
        fslroi "$tmp_dir/mln_ones" "$tmp_dir/mln_right" \
            $right_start $right_width 0 $dim_y 0 $dim_z

        # 3. Zero out left and right flanks
        fslmaths "$tmp_dir/mln_left"  -mul 0 "$tmp_dir/mln_left_z"
        fslmaths "$tmp_dir/mln_right" -mul 0 "$tmp_dir/mln_right_z"

        # 4. Reassemble: left(zeros) | midline(ones) | right(zeros)
        fslmerge -x {output.midline_mask} \
            "$tmp_dir/mln_left_z" "$tmp_dir/mln_strip" "$tmp_dir/mln_right_z"

        # Cleanup intermediates
        imrm "$tmp_dir/mln_ones" \
             "$tmp_dir/mln_left"  "$tmp_dir/mln_left_z" \
             "$tmp_dir/mln_strip" \
             "$tmp_dir/mln_right" "$tmp_dir/mln_right_z" 2>/dev/null || true
        """


# ── MRtrix-based rule ─────────────────────────────────────────────────────────

rule create_midline_mask_mrtrix:
    """
    Build a bilateral sagittal-midline exclusion mask using MRtrix tools.

    Strategy (no Python/nibabel required):
      1. mrinfo    – read dim_x from the MNI template header
      2. mrconvert – import the MNI template to .mif format
      3. mrcalc    – create a uniform-ones image
      4. mrconvert -coord – extract left / midline-strip / right crops
      5. mrcalc    – zero out flanks
      6. mrcat     – reassemble along axis 0

    Output is in MRtrix .mif format and exported to NIfTI for exclusion registration.
    """
    input:
        mni_template=_MNI_TEMPLATE
    output:
        midline_mask="{output_path}/{subject}/masks/midline_mask_mrtrix.mif",
        midline_mask_nifti="{output_path}/{subject}/masks/midline_mask_mrtrix.nii.gz"
    params:
        half_width=_MIDLINE_HW,
        env_file_setter=lambda w: config["singularity"].get("env_file_setter", "")
    container: config["singularity"].get("mrtrix")
    threads: 1
    shell:
        """
        source {params.env_file_setter} {threads}
        mkdir -p "$(dirname {output.midline_mask})"
        tmp_dir=$(dirname {output.midline_mask})

        # Read x-dimension from MNI template header
        dim_x=$(mrinfo {input.mni_template} -size | tr -s ' ' | cut -d' ' -f1)

        half_width={params.half_width}
        midline=$(( dim_x / 2 ))
        x_start=$(( midline - half_width ))
        right_start=$(( midline + half_width ))
        left_end=$(( x_start - 1 ))
        strip_end=$(( right_start - 1 ))
        dim_end=$(( dim_x - 1 ))

        echo "Midline mask (MRtrix): dim_x=$dim_x  midline=$midline  half_width=$half_width  strip=[$x_start, $right_start)"

        # 1. Convert MNI template to .mif; build uniform-ones image
        mrconvert {input.mni_template} "$tmp_dir/mln_ref.mif" -force -quiet
        mrcalc "$tmp_dir/mln_ref.mif" 0 -mul 1 -add "$tmp_dir/mln_ones.mif" -datatype float32 -force -quiet

        # 2. Crop three strips along axis 0 (x)
        mrconvert "$tmp_dir/mln_ones.mif" "$tmp_dir/mln_left.mif"  -coord 0 0:$left_end    -force -quiet
        mrconvert "$tmp_dir/mln_ones.mif" "$tmp_dir/mln_strip.mif" -coord 0 $x_start:$strip_end -force -quiet
        mrconvert "$tmp_dir/mln_ones.mif" "$tmp_dir/mln_right.mif" -coord 0 $right_start:$dim_end -force -quiet

        # 3. Zero out flanks
        mrcalc "$tmp_dir/mln_left.mif"  0 -mul "$tmp_dir/mln_left_z.mif"  -force -quiet
        mrcalc "$tmp_dir/mln_right.mif" 0 -mul "$tmp_dir/mln_right_z.mif" -force -quiet

        # 4. Concatenate: left(zeros) | midline(ones) | right(zeros)
        mrcat "$tmp_dir/mln_left_z.mif" "$tmp_dir/mln_strip.mif" "$tmp_dir/mln_right_z.mif" \
              -axis 0 {output.midline_mask} -force -quiet
        mrconvert {output.midline_mask} {output.midline_mask_nifti} -force -quiet

        # Cleanup intermediates
        rm -f "$tmp_dir/mln_ref.mif"   "$tmp_dir/mln_ones.mif" \
              "$tmp_dir/mln_left.mif"  "$tmp_dir/mln_left_z.mif" \
              "$tmp_dir/mln_strip.mif" \
              "$tmp_dir/mln_right.mif" "$tmp_dir/mln_right_z.mif"
        """
