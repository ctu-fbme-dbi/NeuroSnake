# tensor_fit — diffusion tensor fitting, one rule per backend.
#
# Two independent rules, selected by the `tensor_fit: [fsl, mrtrix]` stage:
#   tensor_fit_mrtrix -> dwi2tensor + tensor2metric
#   tensor_fit_fsl    -> dtifit
# Each writes its own dti/{backend}/ directory, so both can be fitted in the same
# run and compared. Distinct output paths are also why these can be two plain
# rules: nothing is ambiguous, so no ruleorder or shell-level backend switch is
# needed. Both run in the mrtrix container (mrtrix_with_fsl.sif ships FSL too).
#
# The two backends emit an identical 9-map set: FA, MD, AD, RD, L1, L2, L3, V1,
# tensor. FSL has no AD/RD of its own, so they are derived (AD = L1,
# RD = (L2+L3)/2) to keep the sets comparable. All outputs are NIfTI — MRtrix
# picks its format from the extension, so no .mif is written and no mrconvert
# step is needed.
#
# Caveat: `tensor.nii.gz` is NOT comparable across backends. MRtrix orders the
# components D11,D22,D33,D12,D13,D23 while FSL uses Dxx,Dxy,Dxz,Dyy,Dyz,Dzz.
# Parity holds for the eight scalar/vector maps, not the raw tensor's ordering.
#
# Both backends fit the SAME volumes, because both consume one shared
# shell-filtered input (see tensor_fit_prepare_input). Feeding each backend the
# raw eddy output instead would fit the tensor to every shell, which biases the
# diffusivities and makes the two backends disagree — see that rule's comment.
#
# Tensor fitting is also pulled in implicitly by the compartment_quant
# microstructure feature, which consumes whichever backend
# `compartment_quant.microstructure.tensor_backend` names.


# One shared, validated, shell-filtered input for both backends.
#
# The tensor model assumes mono-exponential signal decay, which only holds at low
# b. Fitting it to high-b data violates that assumption, and the two backends then
# disagree, because dwi2tensor (iteratively reweighted log-linear) and dtifit (OLS)
# weight the high-b measurements differently. Hence `tensor_fit.max_bval`, default
# 1000.
#
# Deriving both backends' inputs from one dwiextract guarantees they fit
# identical volumes, and exporting the FSL gradients from that same filtered
# image keeps the triple consistent — pairing a filtered image with the original
# bvecs/bvals would silently mislabel every volume. This mirrors the existing
# .mif -> NIfTI+grad export in preprocess_general.smk's bias_correction_to_nifti.
#
# Shell clustering is MRtrix's own (mrinfo -shell_bvalues -> dwiextract -shells),
# not a tolerance reimplemented here, so scanner jitter cannot split a nominal
# shell. Validation runs here at execution time rather than at parse time because
# the dry-run harness builds the DAG from empty synthetic files that have no
# readable gradients.
rule tensor_fit_prepare_input:
    input:
        dwi_mif="{output_path}/{subject}/eddy/dwi_unbiased.mif",
    params:
        out_dir="{output_path}/{subject}/dti/input",
        selector=str(PROJECT_ROOT / "workflow/scripts/select_tensor_shells.py"),
        max_bval=lambda w: get_tensor_fit_max_bval(),
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        mif=temp("{output_path}/{subject}/dti/input/dwi_tensor.mif"),
        nii=temp("{output_path}/{subject}/dti/input/dwi_tensor.nii.gz"),
        bvecs=temp("{output_path}/{subject}/dti/input/dwi_tensor.bvecs"),
        bvals=temp("{output_path}/{subject}/dti/input/dwi_tensor.bval"),
        manifest="{output_path}/{subject}/dti/shell_selection.tsv",
    threads: lambda w: get_resource('tensor_fit_prepare_input', 'threads', 'light', 4)
    resources:
        mem_mb=lambda w, attempt: get_resource('tensor_fit_prepare_input', 'mem_mb', 'light', 4000) * attempt,
        runtime=lambda w, attempt: get_resource('tensor_fit_prepare_input', 'runtime', 'light', 30) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        # set -e matters here: without it a rejected shell selection would print
        # its error and then fit the tensor anyway.
        r"""
        source {params.env_file_setter} {threads}
        set -eo pipefail
        mkdir -p {params.out_dir} "$(dirname {output.manifest})"
        mrinfo {input.dwi_mif} -shell_bvalues > {params.out_dir}/shell_bvalues.txt
        mrinfo {input.dwi_mif} -shell_sizes   > {params.out_dir}/shell_sizes.txt
        mrinfo {input.dwi_mif} -dwgrad        > {params.out_dir}/dwgrad.txt
        python3 {params.selector} \
            --shell-bvalues {params.out_dir}/shell_bvalues.txt \
            --shell-sizes {params.out_dir}/shell_sizes.txt \
            --grad {params.out_dir}/dwgrad.txt \
            --max-bval {params.max_bval} \
            --shells-out {params.out_dir}/selected_shells.txt \
            --manifest {output.manifest}
        dwiextract {input.dwi_mif} {output.mif} \
            -shells "$(cat {params.out_dir}/selected_shells.txt)" \
            -nthreads {threads} -force
        mrconvert {output.mif} {output.nii} \
            -export_grad_fsl {output.bvecs} {output.bvals} \
            -nthreads {threads} -force
        rm -f {params.out_dir}/shell_bvalues.txt {params.out_dir}/shell_sizes.txt \
              {params.out_dir}/dwgrad.txt {params.out_dir}/selected_shells.txt
        """


rule tensor_fit_mrtrix:
    input:
        dwi_mif="{output_path}/{subject}/dti/input/dwi_tensor.mif",
        mask=lambda w: get_dwi_brain_mask_input(w, "quant"),
    params:
        out_dir="{output_path}/{subject}/dti/mrtrix",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        tensor="{output_path}/{subject}/dti/mrtrix/tensor.nii.gz",
        fa="{output_path}/{subject}/dti/mrtrix/FA.nii.gz",
        md="{output_path}/{subject}/dti/mrtrix/MD.nii.gz",
        ad="{output_path}/{subject}/dti/mrtrix/AD.nii.gz",
        rd="{output_path}/{subject}/dti/mrtrix/RD.nii.gz",
        l1="{output_path}/{subject}/dti/mrtrix/L1.nii.gz",
        l2="{output_path}/{subject}/dti/mrtrix/L2.nii.gz",
        l3="{output_path}/{subject}/dti/mrtrix/L3.nii.gz",
        v1="{output_path}/{subject}/dti/mrtrix/V1.nii.gz",
    threads: lambda w: get_resource('tensor_fit', 'threads', 'default', 6)
    resources:
        mem_mb=lambda w, attempt: get_resource('tensor_fit', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('tensor_fit', 'runtime', 'default', 60) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        # -modulate none on the eigenvalue/eigenvector outputs: tensor2metric
        # defaults to -modulate FA, which would scale L1..L3 and V1 by FA and
        # break parity with dtifit's raw values.
        r"""
        source {params.env_file_setter} {threads}
        mkdir -p {params.out_dir}
        dwi2tensor {input.dwi_mif} {output.tensor} \
            -mask {input.mask} -nthreads {threads} -force
        tensor2metric {output.tensor} -mask {input.mask} -nthreads {threads} -force \
            -fa {output.fa} -adc {output.md} -ad {output.ad} -rd {output.rd}
        tensor2metric {output.tensor} -mask {input.mask} -nthreads {threads} -force \
            -modulate none -num 1 -value {output.l1} -vector {output.v1}
        tensor2metric {output.tensor} -mask {input.mask} -nthreads {threads} -force \
            -modulate none -num 2 -value {output.l2}
        tensor2metric {output.tensor} -mask {input.mask} -nthreads {threads} -force \
            -modulate none -num 3 -value {output.l3}
        """


rule tensor_fit_fsl:
    input:
        dwi_nii="{output_path}/{subject}/dti/input/dwi_tensor.nii.gz",
        bvecs="{output_path}/{subject}/dti/input/dwi_tensor.bvecs",
        bvals="{output_path}/{subject}/dti/input/dwi_tensor.bval",
        mask=lambda w: get_dwi_brain_mask_input(w, "quant"),
    params:
        out_dir="{output_path}/{subject}/dti/fsl",
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', ''),
    output:
        tensor="{output_path}/{subject}/dti/fsl/tensor.nii.gz",
        fa="{output_path}/{subject}/dti/fsl/FA.nii.gz",
        md="{output_path}/{subject}/dti/fsl/MD.nii.gz",
        ad="{output_path}/{subject}/dti/fsl/AD.nii.gz",
        rd="{output_path}/{subject}/dti/fsl/RD.nii.gz",
        l1="{output_path}/{subject}/dti/fsl/L1.nii.gz",
        l2="{output_path}/{subject}/dti/fsl/L2.nii.gz",
        l3="{output_path}/{subject}/dti/fsl/L3.nii.gz",
        v1="{output_path}/{subject}/dti/fsl/V1.nii.gz",
    threads: lambda w: get_resource('tensor_fit', 'threads', 'default', 6)
    resources:
        mem_mb=lambda w, attempt: get_resource('tensor_fit', 'mem_mb', 'default', 8000) * attempt,
        runtime=lambda w, attempt: get_resource('tensor_fit', 'runtime', 'default', 60) * attempt
    container: config['singularity'].get('mrtrix')
    shell:
        # dtifit writes the tensor by default (--save_tensor is a legacy no-op in
        # this FSL build; --no_tensor would suppress it). The trailing rm drops the
        # maps this stage does not declare — S0, MO, V2, V3 — so both backends'
        # directories hold the same nine files.
        r"""
        source {params.env_file_setter} {threads}
        mkdir -p {params.out_dir}
        dtifit -k {input.dwi_nii} -o {params.out_dir}/dti -m {input.mask} \
               -r {input.bvecs} -b {input.bvals}
        mv {params.out_dir}/dti_FA.nii.gz {output.fa}
        mv {params.out_dir}/dti_MD.nii.gz {output.md}
        mv {params.out_dir}/dti_L1.nii.gz {output.l1}
        mv {params.out_dir}/dti_L2.nii.gz {output.l2}
        mv {params.out_dir}/dti_L3.nii.gz {output.l3}
        mv {params.out_dir}/dti_V1.nii.gz {output.v1}
        mv {params.out_dir}/dti_tensor.nii.gz {output.tensor}
        fslmaths {output.l1} {output.ad}
        fslmaths {output.l2} -add {output.l3} -div 2 {output.rd}
        rm -f {params.out_dir}/dti_*.nii.gz
        """
