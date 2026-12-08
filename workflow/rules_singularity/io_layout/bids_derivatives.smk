import json
from pathlib import Path


BIDS_DERIV_NAME = get_bids_derivatives_name()
BIDS_DERIV_DESC = get_bids_derivatives_desc()
BIDS_DERIV_SESSION = get_bids_derivatives_session_label()

if BIDS_DERIV_SESSION:
    BIDS_DERIV_SUBJECT_DIR = f"{{output_path}}/derivatives/{BIDS_DERIV_NAME}/{{subject}}/{BIDS_DERIV_SESSION}"
    BIDS_DERIV_ENTITY_PREFIX = f"{{subject}}_{BIDS_DERIV_SESSION}"
else:
    BIDS_DERIV_SUBJECT_DIR = f"{{output_path}}/derivatives/{BIDS_DERIV_NAME}/{{subject}}"
    BIDS_DERIV_ENTITY_PREFIX = "{subject}"


rule write_bids_derivatives_dataset_description:
    output:
        dataset_description=f"{{output_path}}/derivatives/{BIDS_DERIV_NAME}/dataset_description.json"
    run:
        payload = {
            "Name": get_bids_derivatives_dataset_name(),
            "BIDSVersion": "1.8.0",
            "DatasetType": "derivative",
            "GeneratedBy": [
                {
                    "Name": "NeuroSnake",
                    "Version": str(config.get("version", "unknown")),
                    "Description": "Containerized DWI preprocessing and tractography workflow",
                }
            ],
        }
        out_path = Path(output.dataset_description)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")


rule export_bids_derivatives_core:
    input:
        dwi_nifti="{output_path}/{subject}/eddy/dwi_unbiased.nii.gz",
        dwi_bval="{output_path}/{subject}/eddy/dwi_unbiased.bval",
        dwi_bvec="{output_path}/{subject}/eddy/dwi_unbiased.bvecs",
        t1_nifti=get_bids_derivatives_t1_source_path_wc,
        dataset_description=f"{{output_path}}/derivatives/{BIDS_DERIV_NAME}/dataset_description.json"
    output:
        dwi_nifti=BIDS_DERIV_SUBJECT_DIR + f"/dwi/{BIDS_DERIV_ENTITY_PREFIX}_desc-{BIDS_DERIV_DESC}_dwi.nii.gz",
        dwi_bval=BIDS_DERIV_SUBJECT_DIR + f"/dwi/{BIDS_DERIV_ENTITY_PREFIX}_desc-{BIDS_DERIV_DESC}_dwi.bval",
        dwi_bvec=BIDS_DERIV_SUBJECT_DIR + f"/dwi/{BIDS_DERIV_ENTITY_PREFIX}_desc-{BIDS_DERIV_DESC}_dwi.bvec",
        t1w_nifti=BIDS_DERIV_SUBJECT_DIR + f"/anat/{BIDS_DERIV_ENTITY_PREFIX}_desc-{BIDS_DERIV_DESC}_T1w.nii.gz"
    params:
        env_file_setter=lambda w: config['singularity'].get('env_file_setter', '')
    container: config['singularity'].get('bash_python')
    threads: 1
    shell:
        """
            source {params.env_file_setter} {threads}
            mkdir -p "$(dirname {output.dwi_nifti})" "$(dirname {output.t1w_nifti})"
            cp -f {input.dwi_nifti} {output.dwi_nifti}
            cp -f {input.dwi_bval} {output.dwi_bval}
            cp -f {input.dwi_bvec} {output.dwi_bvec}
            cp -f {input.t1_nifti} {output.t1w_nifti}
        """
