from pathlib import Path


RULES = (
    Path(__file__).resolve().parents[2]
    / "rules_singularity"
    / "preprocess"
    / "preprocess_general.smk"
)


def test_raw_b0_brain_mask_is_explicitly_binary_and_not_the_bet_intensity_output():
    source = RULES.read_text()
    rule = source.split("rule b0_brain_mask_fsl:", 1)[1].split(
        "rule bias_correction_mri3:", 1
    )[0]

    assert 'mean_b0_brain="{output_path}/{subject}/masks/mean_b0_brain_fsl.nii.gz"' in rule
    assert (
        'mean_b0_brain_mask="{output_path}/{subject}/masks/'
        'mean_b0_brain_mask_fsl.nii.gz"'
    ) in rule
    assert (
        'bet_generated_mask=lambda w: ('
        in rule
    )
    assert (
        'f"{w.output_path}/{w.subject}/masks/mean_b0_brain_fsl_mask.nii.gz"'
        in rule
    )
    assert 'bet {input.meanb0_nifti} "{output.mean_b0_brain}" -m -f 0.3 -R' in rule
    assert (
        'mv "{params.bet_generated_mask}" "{output.mean_b0_brain_mask}"'
        in rule
    )
    assert 'bet {input.meanb0_nifti} "{output.mean_b0_brain_mask}"' not in rule
