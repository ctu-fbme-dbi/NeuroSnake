"""
Shared MRtrix tractography support rules.

This module keeps cross-cutting conversion helpers used by both ct/st
tractography variants.
"""


rule seed_to_mif_mrtrix:
    """
    Convert DWI-space corrected seed mask to MRtrix .mif.
    """
    input:
        seed_nifti="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.nii.gz"
    output:
        seed_mif="{output_path}/{subject}/masks_dwi/seed_masks/seed_{hemisphere}_from_mni_in_DWI_{alg}_corrected.mif"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    container: config['singularity'].get('mrtrix')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mrconvert {input.seed_nifti} {output.seed_mif} -force
        """


rule target_to_mif_mrtrix:
    """
    Convert per-target DWI-space mask to MRtrix .mif.
    """
    input:
        target_nifti="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_{alg}_thr.nii.gz"
    output:
        target_mif="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{compartment}/{name}_from_mni_in_DWI_{alg}_thr.mif"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    container: config['singularity'].get('mrtrix')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mrconvert {input.target_nifti} {output.target_mif} -force
        """


rule composite_target_to_mif_mrtrix:
    """
    Convert composite target mask to MRtrix .mif.
    """
    input:
        composite_nifti="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{hemisphere}_{compartment}_{alg}_composite_target.nii.gz"
    output:
        composite_mif="{output_path}/{subject}/masks_dwi/target_{hemisphere}/{hemisphere}_{compartment}_{alg}_composite_target.mif"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    container: config['singularity'].get('mrtrix')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mrconvert {input.composite_nifti} {output.composite_mif} -force
        """


rule midline_exclusion_to_mif_mrtrix:
    """
    Convert midline exclusion mask to binary MRtrix .mif.
    Source is resolved by config `midline_exclusion`:
      - supplied_dwi: use provided DWI-space mask directly
      - existing/generated: use transformed DWI-space exclusion by configured name
    """
    input:
        midline_nifti=get_midline_exclusion_source_nifti
    output:
        midline_mif="{output_path}/{subject}/masks_dwi/exclusion_masks/midline_exclude_{alg}.mif"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    container: config['singularity'].get('mrtrix')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mrcalc {input.midline_nifti} 0 -gt {output.midline_mif} -force
        """
